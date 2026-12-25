# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One owner of the plan agent-type set: `plan` (full card) and `plan-lite` (lite card) are both plan agents.

Hooks that treat `plan-lite` like `plan` (write allowlist, explore budget, context injection) call `is_plan_type`
instead of comparing the type string. Stdlib only, no I/O.
"""

PLAN_TYPES = ("plan", "plan-lite")


def is_plan_type(t) -> bool:
    return isinstance(t, str) and t in PLAN_TYPES
