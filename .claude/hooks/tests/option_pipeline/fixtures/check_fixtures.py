"""Self-check for the option-pipeline fixtures. Usage: python3 -I check_fixtures.py [fixtures_dir]
Exits 0 when every structural check passes, 1 otherwise. Stdlib only."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[1] if len(sys.argv) > 1 else HERE
errors = []
BANNED = ("proj" + "ects/", "sess" + "ions/")
MAX_FILE = 300 * 1024
MAX_TOTAL = 400 * 1024


def err(msg):
    errors.append(msg)


def load(name):
    p = os.path.join(D, name)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        err("%s: cannot load: %s" % (name, e))
        return None


def need(obj, keys, where):
    for k in keys:
        if k not in obj:
            err("%s: missing key %r" % (where, k))


def walk_strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from walk_strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk_strings(v)


# ---- auq_denials
a = load("auq_denials.json")
if a is not None:
    cs = a.get("cases", [])
    if len(cs) != 18 or a.get("count") != 18:
        err("auq_denials: expected 18 cases, got %d (count=%r)" % (len(cs), a.get("count")))
    ids = [c.get("id") for c in cs]
    if ids != ["D%d" % i for i in range(1, 19)]:
        err("auq_denials: ids are not D1..D18 in order: %r" % ids)
    for c in cs:
        w = "auq_denials.%s" % c.get("id")
        need(c, ["id", "source_session_short", "ts", "tool_input", "features", "historical_outcome",
                 "human_label", "expected_v2", "ambiguous", "rationale"], w)
        qs = c.get("tool_input", {}).get("questions", [])
        if not qs:
            err(w + ": no questions")
        f = c.get("features", {})
        need(f, ["n_questions", "n_options", "consent_shaped", "prefilled"], w + ".features")
        if f.get("n_questions") != len(qs):
            err(w + ": n_questions mismatch")
        if f.get("n_options") != sum(len(q.get("options", [])) for q in qs):
            err(w + ": n_options mismatch")
        for q in qs:
            if len(q.get("question", "")) > 600:
                err(w + ": question text over 600 chars")
            need(q, ["question", "options", "multiSelect"], w + ".question")
        e = c.get("expected_v2", {})
        need(e, ["interactive", "headless"], w + ".expected_v2")
        need(c, ["class", "hook_hint", "lineage_v1"], w)
        cls = c.get("class", {}).get("value")
        if cls not in ("C", "U", "D"):
            err(w + ": bad class %r" % cls)
        if (cls == "C") != bool(f.get("consent_shaped")):
            err(w + ": class C disagrees with features.consent_shaped")
        if f.get("prefilled"):
            err(w + ": features.prefilled must be false (a model-supplied answers object is ignored, no class P in v1)")
        ia = e.get("interactive", {}).get("action")
        if ia != ("allow" if cls == "U" else "allow+nudge"):
            err(w + ": interactive action %r inconsistent with class %r" % (ia, cls))
        if e.get("headless", {}).get("action") not in ("deny", "allow"):
            err(w + ": bad headless action")
        if e.get("headless", {}).get("after_cap", {}).get("released_by") != "cap":
            err(w + ": headless after_cap must release by cap")
        if c.get("hook_hint", {}).get("tier") not in ("T1", "T2"):
            err(w + ": hook_hint tier must be T1 or T2 (the hook never emits T0)")
        lid = c.get("lineage_v1", {}).get("id")
        if lid is not None and not (isinstance(lid, str) and lid.startswith("lq-") and len(lid) == 19):
            err(w + ": bad lineage_v1 id")
        if c.get("ambiguous") and not c.get("ambiguity"):
            err(w + ": ambiguous without explanation")
        if not c.get("ambiguous") and c.get("ambiguity"):
            err(w + ": ambiguity text on non-ambiguous case")
        for ra in c.get("resolved_ambiguity", []):
            if not ra.get("resolution"):
                err(w + ": resolved_ambiguity without resolution")
        if c.get("human_label", {}).get("label", "") == "":
            err(w + ": empty human label")
    lids = [c.get("lineage_v1", {}).get("id") for c in cs]
    if len(set(lids)) != len(lids):
        err("auq_denials: two cases share a v1 lineage id (no exact duplicate question expected)")

# ---- stop_firings
s = load("stop_firings.json")
if s is not None:
    fs = s.get("firings", [])
    if len(fs) != 9 or s.get("count") != 9:
        err("stop_firings: expected 9, got %d" % len(fs))
    if [x.get("id") for x in fs] != ["F%d" % i for i in range(1, 10)]:
        err("stop_firings: ids are not F1..F9 in order (S1..S9 are stage names)")
    for x in fs:
        w = "stop_firings.%s" % x.get("id")
        need(x, ["id", "source_session_short", "ts", "qhash", "quoted_text", "label", "expected_v2",
                 "last_assistant_message", "full_message", "s5_regex_on_quote"], w)
        if len(x.get("quoted_text", "")) > 600:
            err(w + ": quoted_text over 600 chars")
        if x.get("label") not in ("TP", "FP"):
            err(w + ": label must be TP or FP")
        if x.get("full_message") != "quote only" and not x.get("last_assistant_message"):
            err(w + ": neither a full last_assistant_message nor the quote-only marker")
        e = x.get("expected_v2", {})
        m = bool(x.get("s5_regex_on_quote", {}).get("match"))
        if e.get("headless", {}).get("action") != ("block" if m else "allow"):
            err(w + ": headless expectation disagrees with s5_regex_on_quote")
        if e.get("interactive", {}).get("action") != "allow":
            err(w + ": interactive S5 never blocks")
        if e.get("lineage_id") is not None:
            err(w + ": S5 lineage_id must be null")
        if e.get("channel", {}).get("asserted") is not False:
            err(w + ": channel must be marked unasserted")

# ---- decisions_i58
d = load("decisions_i58.json")
if d is not None:
    ds = d.get("decisions", [])
    if len(ds) != 7 or d.get("count") != 7:
        err("decisions_i58: expected 7, got %d" % len(ds))
    for x in ds:
        w = "decisions_i58.%s" % x.get("id")
        need(x, ["id", "historical_record", "inferred_alternatives", "chosen", "proposed_tier", "expected_v2"], w)
        alts = x.get("inferred_alternatives", [])
        if len(alts) < 2:
            err(w + ": fewer than 2 alternatives")
        if not all(a_.get("inferred") is True for a_ in alts):
            err(w + ": every alternative must be flagged inferred")
        if x.get("chosen") not in [a_.get("id") for a_ in alts]:
            err(w + ": chosen is not one of the alternatives")
        t = x.get("proposed_tier", {})
        if t.get("tier") not in ("T0", "T1", "T2") or not t.get("reason"):
            err(w + ": bad proposed_tier")
        r = x.get("expected_v2", {})
        if r.get("record_required") is not True:
            err(w + ": record_required must be true")
        if "lineage_id" in r.get("required_fields", []):
            err(w + ": lineage_id is optional in v2 (hook-assigned)")
        if not str(r.get("ld_lineage", {}).get("id", "")).startswith("ld-"):
            err(w + ": missing ld_lineage id")
        need_ref = t.get("tier") != "T0"
        if ("pipeline_ref" in r.get("required_fields", [])) != need_ref or r.get("pipeline_ref_required") != need_ref:
            err(w + ": pipeline_ref requirement inconsistent with tier")

# ---- golden_lineage
g = load("golden_lineage.json")
if g is not None:
    need(g, ["stopwords_sha256", "cases", "self_decision_lineage", "sentence_keys", "record_filenames", "block_hashes"], "golden_lineage")
    ids = [c.get("id") for c in g.get("cases", [])]
    if len(ids) != len(set(ids)):
        err("golden_lineage: duplicate case ids")
    if sum(1 for c in g.get("cases", []) if c.get("source") == "auq_denials") != 18:
        err("golden_lineage: expected the 18 denial cases")
    if not any(c.get("lineage_id") is None for c in g.get("cases", [])):
        err("golden_lineage: needs a case with no lineage (empty token set)")

# ---- synthetic_auq
sy = load("synthetic_auq.json")
if sy is not None:
    need(sy, ["cases", "state_cases", "session_id_cases", "lock_cases", "lineage_flood", "lineage_pairs_v1_1"], "synthetic_auq")
    cl = {c.get("class") for c in sy.get("cases", [])}
    if not {"U", "D"} <= cl or "P" in cl:
        err("synthetic_auq: needs U and D cases and no class P")
    if not any("agent_id" in c.get("payload", {}) for c in sy.get("cases", [])):
        err("synthetic_auq: needs subagent (agent_id) cases")
    if not any(c.get("payload", {}).get("agent_id") and c.get("payload", {}).get("session_id") not in ("sess-syn", "") for c in sy.get("cases", [])):
        err("synthetic_auq: needs a subagent case with a different session_id")
    for c_ in sy.get("cases", []):
        st_ = c_.get("state_before")
        if st_ is not None and (set(st_.get("session", {})) != {"blocks", "stop_blocks", "pipeline_releases"} or "lineage_releases" not in st_):
            err("synthetic_auq: case %s state_before does not follow the round 2 state shape" % c_.get("id"))
    for p_ in sy.get("lineage_pairs_v1_1", {}).get("pairs", []):
        if (p_.get("score", 0) >= 0.40) != bool(p_.get("expect_link_at_0.40")):
            err("synthetic_auq: pair %s expectation disagrees with its score" % p_.get("id"))

# ---- hygiene: size, banned strings, README present
total = 0
for fn in sorted(os.listdir(D)):
    p = os.path.join(D, fn)
    if not os.path.isfile(p):
        continue
    sz = os.path.getsize(p)
    total += sz
    if sz > MAX_FILE:
        err("%s: over 300 KB" % fn)
    if fn == os.path.basename(__file__):
        continue  # this file builds the banned strings from pieces
    try:
        txt = open(p, encoding="utf-8").read()
    except Exception as e:  # noqa: BLE001
        err("%s: unreadable: %s" % (fn, e))
        continue
    for b in BANNED:
        if b in txt:
            err("%s: contains banned path string %r" % (fn, b))
if total > MAX_TOTAL:
    err("total size %d exceeds 400 KB" % total)
if not os.path.isfile(os.path.join(D, "README.md")):
    err("README.md missing")

if errors:
    for m in errors:
        print("FAIL:", m)
    sys.exit(1)
print("OK: 18 AUQ denials, 9 Stop firings, 7 i58 decisions, golden lineage, synthetic cases; total %d bytes" % total)
