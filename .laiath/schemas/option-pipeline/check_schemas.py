#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stdlib-only check of the option-pipeline JSON Schemas and their samples.

Implements the JSON Schema (draft 2020-12) subset the three schemas use:
type (string or list), enum, const, required, properties, additionalProperties
(false), items, minItems, maxItems, uniqueItems, minLength, maxLength, pattern,
minimum, maximum, format "date-time", allOf, if/then, local "#/$defs/..." $ref.
Plus semantic rules JSON Schema cannot express (see SEMANTIC): chosen is an alternative, declared tier
at or above the R/B floor (V4), pipeline-record review directions per tier, event stage rules.

Usage: python3 -I .laiath/schemas/option-pipeline/check_schemas.py [dir]
Each invalid sample carries "expect", a substring that must appear in one of the errors, so a sample cannot
pass for an unrelated reason. Exit 0 when every valid sample passes and every invalid sample fails for its
stated reason; else 1.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime

DT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")
SUPPORTED = {
    "$schema", "$id", "title", "type", "enum", "const", "required", "properties",
    "additionalProperties", "items", "minItems", "maxItems", "uniqueItems",
    "minLength", "maxLength", "pattern", "minimum", "maximum", "format",
    "allOf", "if", "then", "$ref", "$defs",
}


def _type_ok(value, name):
    if name == "null":
        return value is None
    if name == "boolean":
        return isinstance(value, bool)
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if name == "string":
        return isinstance(value, str)
    if name == "array":
        return isinstance(value, list)
    if name == "object":
        return isinstance(value, dict)
    raise ValueError("unsupported type " + name)


def _date_time_ok(s):
    if not DT_RE.match(s):
        return False
    try:
        datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def validate(value, schema, root, path="$"):
    """Return a list of error strings (empty when valid)."""
    unknown = set(schema) - SUPPORTED
    if unknown:
        raise ValueError("unsupported keywords %s at %s" % (sorted(unknown), path))
    errs = []
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError("only local refs supported: " + ref)
        node = root
        for part in ref[2:].split("/"):
            node = node[part]
        errs += validate(value, node, root, path)
    if "type" in schema:
        names = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(value, n) for n in names):
            return errs + ["%s: type %s expected, got %r" % (path, names, type(value).__name__)]
    if "const" in schema and (value != schema["const"] or isinstance(value, bool) != isinstance(schema["const"], bool)):
        errs.append("%s: expected const %r" % (path, schema["const"]))
    if "enum" in schema and value not in schema["enum"]:
        errs.append("%s: %r not in enum" % (path, value))
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append("%s: shorter than %d" % (path, schema["minLength"]))
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errs.append("%s: longer than %d" % (path, schema["maxLength"]))
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append("%s: does not match %s" % (path, schema["pattern"]))
        if schema.get("format") == "date-time" and not _date_time_ok(value):
            errs.append("%s: not a date-time" % path)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append("%s: below minimum %s" % (path, schema["minimum"]))
        if "maximum" in schema and value > schema["maximum"]:
            errs.append("%s: above maximum %s" % (path, schema["maximum"]))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append("%s: fewer than %d items" % (path, schema["minItems"]))
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errs.append("%s: more than %d items" % (path, schema["maxItems"]))
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) != len(value):
            errs.append("%s: items not unique" % path)
        if "items" in schema:
            for i, v in enumerate(value):
                errs += validate(v, schema["items"], root, "%s[%d]" % (path, i))
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errs.append("%s: missing required %s" % (path, key))
        props = schema.get("properties", {})
        for key, sub in props.items():
            if key in value:
                errs += validate(value[key], sub, root, path + "." + key)
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    errs.append("%s: unexpected property %s" % (path, key))
    for sub in schema.get("allOf", []):
        errs += validate(value, sub, root, path)
    if "if" in schema and "then" in schema and not validate(value, schema["if"], root, path):
        errs += validate(value, schema["then"], root, path)
    return errs


def semantic_decision(d):
    errs = []
    ids = [a.get("id") for a in d.get("alternatives", []) if isinstance(a, dict)]
    if len(set(ids)) != len(ids):
        errs.append("alternative ids not unique")
    if d.get("chosen") not in ids:
        errs.append("chosen is not an alternative id")
    t = d.get("tier", {})
    rank = {"T0": 0, "T1": 1, "T2": 2}
    if t.get("reversibility") == "R2" or t.get("blast") == "B3":
        floor = "T2"
    elif t.get("reversibility") == "R0" and t.get("blast") == "B1":
        floor = "T0"
    else:
        floor = "T1"
    chosen_alt = next((a for a in d.get("alternatives", []) if isinstance(a, dict) and a.get("id") == d.get("chosen")), None)
    if chosen_alt and str(t.get("reversibility")) < str(chosen_alt.get("reversibility")):
        errs.append("tier reversibility %s is below the chosen alternative's %s (tier is computed on the chosen alternative)" % (
            t.get("reversibility"), chosen_alt.get("reversibility")))
    if rank.get(t.get("level"), 0) < rank[floor]:
        errs.append("declared tier %s is below the %s floor for %s/%s (V4)" % (
            t.get("level"), floor, t.get("reversibility"), t.get("blast")))
    if d.get("escalated_to_user") is True and (("user_only_reason" in d) == ("section4_condition" in d)):
        errs.append("an escalated decision names exactly one of user_only_reason and section4_condition")
    return errs


def semantic_record(r):
    errs = []
    ids = [c.get("id") for c in r.get("scout", {}).get("candidates", []) if isinstance(c, dict)]
    if len(set(ids)) != len(ids):
        errs.append("candidate ids not unique")
    if r.get("synthesis", {}).get("chosen") not in ids:
        errs.append("synthesis.chosen is not a candidate id")
    dirs = [v.get("direction") for v in r.get("reviews", []) if isinstance(v, dict)]
    if r.get("tier") == "T1" and "general" not in dirs:
        errs.append('T1 needs one review with direction general: set "direction": "general" on the option-reviewer review')
    if r.get("tier") == "T2" and not {"feasibility", "reversibility-blast", "intent-scope"} <= set(dirs):
        errs.append("T2 needs the three directions feasibility, reversibility-blast and intent-scope")
    return errs


def semantic_event(e):
    errs = []
    stage = e.get("stage")
    if stage == "S5" and e.get("lineage_id") is not None:
        errs.append("S5 carries lineage_id null (no AUQ lineage join)")
    if stage in ("S4", "S5") and e.get("key") is None:
        errs.append("%s needs a dedup key" % stage)
    if stage in ("S3b", "S6") and e.get("decision_records") is None:
        errs.append("%s needs decision_records" % stage)
    if stage == "S1" and (e.get("headless") or e.get("subagent")):
        errs.append("S1 is interactive main only")
    if stage == "S2" and not (e.get("headless") or e.get("subagent")):
        errs.append("S2 is headless or subagent only")
    if e.get("released_by") == "chain" and e.get("surface") != "Stop":
        errs.append("chain is a Stop release (one block per chain)")
    return errs


SEMANTIC = {
    "decision-json.schema.json": semantic_decision,
    "pipeline-record.schema.json": semantic_record,
    "event.schema.json": semantic_event,
}


def check(instance, schema, root, name):
    errs = validate(instance, schema, root)
    if not errs:
        errs = SEMANTIC[name](instance)
    return errs


def main(argv):
    base = argv[1] if len(argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    failures = 0
    for fname in sorted(os.listdir(os.path.join(base, "samples"))):
        if not fname.endswith(".samples.json"):
            continue
        with open(os.path.join(base, "samples", fname), encoding="utf-8") as fh:
            samples = json.load(fh)
        name = samples["schema"]
        with open(os.path.join(base, name), encoding="utf-8") as fh:
            schema = json.load(fh)
        if len(samples["valid"]) < 3 or len(samples["invalid"]) < 3:
            print("FAIL %s: expected at least 3 valid and 3 invalid samples" % fname)
            failures += 1
        for i, inst in enumerate(samples["valid"], 1):
            errs = check(inst, schema, schema, name)
            ok = not errs
            print("%s %s valid-%d %s" % ("ok  " if ok else "FAIL", name, i, "; ".join(errs)))
            failures += 0 if ok else 1
        for i, item in enumerate(samples["invalid"], 1):
            errs = check(item["instance"], schema, schema, name)
            want = item.get("expect")
            ok = bool(errs) and bool(want) and any(want in e for e in errs)
            print("%s %s invalid-%d (%s) -> %s%s" % ("ok  " if ok else "FAIL", name, i, item["why"], errs[0] if errs else "ACCEPTED",
                                                    "" if ok else " [expected %r]" % want))
            failures += 0 if ok else 1
    print("failures: %d" % failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
