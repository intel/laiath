#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Single-source RULE CARD loader (plan 18.2). Source: `_rule_card.json` next to this file.

API
  card_text() -> str   header line plus one `<TIER> RC<n> [who] [enforcer stem] text` line each; "" on a load error
  line(id) -> str      `RULE RC<n>: <text>`; "" for an unknown id or a load error
  tiered_line(id) -> str  `<TIER> RULE RC<n>: <text>`; never empty on a load error (literal FALLBACK); "" for an unknown id
  gate_lines(gate) -> list  tiered_line of every card line whose `gate` equals the hook stem; [] on error
  load() -> dict       the parsed card; {} on a load error

Stdlib only, fail-open: a load error logs through `_hook_errors.record_hook_error` (mode "note") and returns empty.
"""
import json
import os
import sys

TIERS = ("CRITICAL-GATE", "CRITICAL", "IMPORTANT", "NOTE", "TIP")
FALLBACK = "see the RULE CARD block in AGENTS.md; apply this denial's NEXT line once, else report it blocked."

_DIR = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(_DIR, "_rule_card.json")


def _log(exc):
    try:
        if _DIR not in sys.path:
            sys.path.insert(0, _DIR)
        import _hook_errors as _herr
        _herr.record_hook_error("_rule_card", exc, None, "note")
    except BaseException:
        pass


def load():
    try:
        with open(PATH, encoding="utf-8") as f:
            card = json.load(f)
        if not isinstance(card, dict) or not isinstance(card.get("lines"), list):
            raise ValueError("rule card shape")
        return card
    except Exception as e:
        _log(e)
        return {}


def _label(ln):
    # an optional `tag` names the mechanism when it differs from the enforcer file stem (stop-gate)
    if ln.get("tag"):
        return ln["tag"]
    return os.path.splitext(os.path.basename(ln["enforcer"]))[0]


def card_text():
    card = load()
    if not card:
        return ""
    try:
        out = [card["header"]]
        out += [
            f"{ln['tier'] + ' ' if ln.get('tier') in TIERS else ''}{ln['id']} [{ln['who']}] [{_label(ln)}] {ln['text']}"
            for ln in card["lines"]
        ]
        return "\n".join(out)
    except Exception as e:
        _log(e)
        return ""


def line(rid):
    for ln in load().get("lines", []):
        if ln.get("id") == rid:
            return f"RULE {rid}: {ln['text']}"
    return ""


def tiered_line(rid):
    try:
        card = load()
        if not card:
            return f"CRITICAL-GATE RULE {rid}: {FALLBACK}"
        for ln in card.get("lines", []):
            if ln.get("id") == rid:
                tier = ln.get("tier") if ln.get("tier") in TIERS else "IMPORTANT"
                return f"{tier} RULE {rid}: {ln['text']}"
        return ""
    except Exception as e:
        _log(e)
        return f"CRITICAL-GATE RULE {rid}: {FALLBACK}"


def gate_lines(gate):
    try:
        return [tiered_line(ln["id"]) for ln in load().get("lines", []) if ln.get("gate") == gate]
    except Exception as e:
        _log(e)
        return []
