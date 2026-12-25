# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Estimated USD cost per request from token counts (family price table, mirrors the external analyzer's price table)."""
import json
import os

# USD per MTok (input, output); cache read 0.1x, 5m write 1.25x, 1h write 2x of input.
PRICING = {'opus': (5.0, 25.0), 'sonnet': (3.0, 15.0), 'haiku': (1.0, 5.0)}


def _apply_env():
    raw = os.environ.get('HAX_PRICING')
    if not raw:
        return
    try:
        data = json.loads(raw)
        upd = {str(k).lower(): (float(v[0]), float(v[1])) for k, v in data.items()}
    except (ValueError, TypeError, IndexError, AttributeError):
        return
    PRICING.update(upd)


_apply_env()


def family(model):
    m = (model or '').lower()
    for k in PRICING:
        if k in m:
            return k
    return None


def est_cost(model, inp, out, cr, cc5, cc1h):
    if not (inp or out or cr or cc5 or cc1h):
        return 0.0
    fam = family(model)
    if fam is None:
        return None
    pin, pout = PRICING[fam]
    return (inp * pin + cr * 0.1 * pin + cc5 * 1.25 * pin + cc1h * 2.0 * pin + out * pout) / 1e6
