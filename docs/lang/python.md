---
name: python
description: Python code quality and authoring standards.
language: python
---

## Python Code Quality Standards

### Version & Style

| Setting            | Value                                                                   |
| ------------------ | ----------------------------------------------------------------------- |
| Python version     | 3.10+                                                                   |
| Style guide        | Google Python Style Guide                                               |
| Indentation        | 4 spaces (never tabs)                                                   |
| Line length        | 99 characters max (100 for comments/docstrings if needed)               |
| Future annotations | `from __future__ import annotations` in every file that uses type hints |

### Naming Conventions

| Scope                 | Convention                              | Examples                                  |
| --------------------- | --------------------------------------- | ----------------------------------------- |
| Functions & variables | `snake_case` — descriptive verb phrases | `calculate_mean`, `validate_input`        |
| Classes               | `PascalCase` — clear concept nouns      | `LinearRegression`, `DataValidator`       |
| Constants             | `UPPER_CASE` — descriptive names        | `MAX_ITERATIONS`, `DEFAULT_LEARNING_RATE` |

Avoid single-letter or ambiguous names (`c`, `t`, `i`) except inside tight loops.

### Documentation Standard

> [!CAUTION]
> **Enforce this standard unconditionally — never replicate existing code style.**
> Existing code in a workspace is often incomplete or non-compliant. The most
> common failure mode is pattern-matching against surrounding functions and
> unconsciously copying their incomplete style instead of enforcing this standard.
> Apply this format to **every function you write or modify**, regardless of what
> the rest of the file looks like.

Every module, class, and public function **must** have a Google-format docstring with `Args`, `Returns`, `Raises`, and a runnable `Example`:

```python
def calculate_euclidean_distance(point_a: tuple, point_b: tuple) -> float:
    """Calculates the Euclidean distance between two points in n-dimensional space.

    Args:
        point_a (tuple): Coordinates of the first point as (x1, x2, ..., xn).
        point_b (tuple): Coordinates of the second point as (x1, x2, ..., xn).

    Returns:
        float: The Euclidean distance between point_a and point_b.

    Raises:
        ValueError: If points have different dimensions.
        TypeError: If inputs are not iterable numeric sequences.

    Example:
        >>> calculate_euclidean_distance((0, 0), (3, 4))
        5.0
    """
```

### Local Module Import Style

Apply two orthogonal rules that together cover every case. Never mix styles within the same file.

**Rule 1 — Intra-package vs. cross-package (what to import)**

| Relationship                                                                                | Required style                                          | Rationale                                                           |
| ------------------------------------------------------------------------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------- |
| Importing a sibling module **within the same package** (same directory, same `__init__.py`) | Relative: `from .module import name`                    | Portable across any sys.path root; survives package renames         |
| Importing from **a different package**                                                      | Absolute from the applicable sys.path root (see Rule 2) | Makes origin unambiguous; no implicit dependency on package context |

> **CLI entry-point exception**: files that have `if __name__ == "__main__":` and are invoked as `python file.py` (not `python -m package.module`) run as `__main__` with no package context. Relative imports fail in this case even for intra-package siblings. Such files must use **absolute imports** for all their imports, including siblings, with the sys.path root provided by `rootutils.setup_root()` (see Rule 2). Pure library modules (never run directly) are not affected by this exception.

**Rule 2 — Absolute import root (which prefix to use for cross-package imports)**

The correct prefix depends on which directory rootutils (or the test runner) places on `sys.path`:

| File location                                                                                         | sys.path root              | Cross-package import prefix                                           |
| ----------------------------------------------------------------------------------------------------- | -------------------------- | --------------------------------------------------------------------- |
| Shared library code (always imported, never executed directly)                                        | Project root               | Full dotted path from project root: `from pkg.sub.module import name` |
| Standalone runner script (executed as `python script.py`; rootutils adds a sub-directory to sys.path) | That sub-directory         | Omit the sub-directory name: `from sibling_subdir.module import name` |
| Test files                                                                                            | Project root (test runner) | Full dotted path from project root, always                            |

**Examples:**

```python
# ── Intra-package (Rule 1: always relative) ──────────────────────────────────
# Inside pkg/subpkg/processor.py importing from pkg/subpkg/models.py:
from .models import DataRecord          # correct ✓
from pkg.subpkg.models import DataRecord  # wrong — absolute for intra-package ✗

# ── Cross-package from shared library code (Rule 2: project-root absolute) ───
# Inside pkg/subpkg/processor.py importing from pkg/utils/helpers.py:
from pkg.utils.helpers import format_output   # correct ✓
from .helpers import format_output            # wrong — .helpers is not a sibling ✗

# ── Cross-package from a standalone runner script (Rule 2: sub-dir absolute) ─
# Inside .harness/scripts/check_index.py (rootutils adds .harness/scripts/ to sys.path):
from session.io import append_event    # correct — omit the '.harness.scripts.' prefix ✓
from scripts.session.io import append_event  # wrong — .harness/scripts/ is already root ✗
from .session.io import append_event   # wrong — relative only for same package ✗

# ── Test file (Rule 2: always project-root absolute) ─────────────────────────
from pkg.subpkg.processor import process   # correct ✓
from harness.scripts.check_index import main  # correct ✓
```

**Never use bare unqualified imports** for local modules (`from module import name` where `module` is a project file). Bare imports rely on accidental `sys.path` state and break silently when the working directory changes.

**Module filenames within a package must not carry a leading underscore.** The `_` prefix is reserved for functions, methods, and variables to signal internal/private scope. Applied to a filename it is misleading and inconsistent with the rest of the package — use a plain descriptive name instead (e.g. `patterns.py`, not `_patterns.py`). The sole exceptions are the dunder files mandated by Python itself (`__init__.py`, `__main__.py`).

### Mathematical & Scientific Terminology

Use accepted domain conventions — never invent abbreviations.

| Domain         | Accepted terms                                                         |
| -------------- | ---------------------------------------------------------------------- |
| ML             | `x_train`, `y_test`, `weights`, `bias`, `loss`, `accuracy`, `gradient` |
| Statistics     | `mean`, `variance`, `std`, `residual`                                  |
| Linear algebra | `eigenvalue`, `jacobian`, `hessian`                                    |
| Greek letters  | `alpha`, `beta`, `gamma` when standard in the domain                   |

### Code Quality Priority Order

1. **Readability** — self-documenting names and docstrings
2. **Maintainability** — consistent, predictable patterns
3. **Correctness** — mathematical and logical accuracy
4. **Efficiency** — optimize only after clarity is established

## Iron Law — Test-Driven Development

> [!CAUTION]
> **NO IMPLEMENTATION CODE WRITTEN BEFORE A FAILING TEST EXISTS.**
>
> This rule applies to every new function, method, or logic branch — regardless of
> apparent simplicity, time pressure, or "just sketching" intent.
>
> Required sequence before any implementation code:
>
> 1. Write the failing test. Save it under `<project_root>/tests/`.
> 2. Run the test — confirm it fails for the expected reason.
> 3. Only then write implementation code.
>
> **Rationalization red flags:**
>
> | Thought                                     | Reality                                                         |
> | ------------------------------------------- | --------------------------------------------------------------- |
> | "I'll add tests after"                      | Tests written after are not TDD. Write the test first.          |
> | "This is too simple to need a test"         | Simplicity does not exempt — every new logic path needs a test. |
> | "The user didn't ask for tests"             | TDD is a process requirement, not a user request.               |
> | "I'll just sketch the implementation first" | No. Write the test first. Delete any sketch before testing.     |
