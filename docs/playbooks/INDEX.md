# Playbook Index

This is the registry of every Playbook in `docs/playbooks/`, parallel to
`docs/standards/INDEX.md` but lighter, since a playbook carries no
version-status lifecycle the way a true standard does — see `playbook-spec.md` (SID-008) §1 for
why a playbook is a different document kind from a standard, and that same file's §2.7 for the
registration obligation this index exists to satisfy.

Whenever a new playbook is created, add a row to the table below **in the same commit** — an
index update deferred to a follow-up commit is functionally identical to never updating it, since
no other mechanism re-checks this file's currency.

A playbook has no `standard_id` and no `Version` or `Status` column to track here, because
`playbook-spec.md` §1 forbids a playbook from carrying that lifecycle apparatus at all. What this
table tracks instead is discoverability: which file, what class of task it serves, and where its
required-reference-materials manifest lives, so a reader can find the right playbook and the
right section of it without opening every file in the directory.

______________________________________________________________________

## Playbooks

| File                              | Task-Class Summary                                                                                                                                                          | Required-Reference-Materials Manifest |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| `instruction-standards-bootstrap.md` | Auditing, reconstructing, or authoring any agent-loaded instruction markdown file, with a detailed merged procedure for the specific, narrower case of a file governed jointly by `instruction-document-attention-standard.md` (SID-004), `context-scoping-and-compaction-standard.md` (SID-005), and `dispatch-context-scoping-standard.md` (SID-006) | §3.3 — Determining Full Audit Scope Before Dispatch (the fixed five-dimension audit-scope baseline) |
| `hook-script-playbook.md` | Programming a new Claude Code hook script, auditing an existing one, and the standalone-reasoning or diagnostic sub-task either may require (e.g. why a hook's output didn't reach the transcript) | Required-Reference-Materials Manifest — per-pattern (author-new vs. audit-existing) section lists against `hook-script-programming-standard.md` (SID-009), `dispatch-context-scoping-standard.md` (SID-006), and `task-decomposition-standard.md` (SID-007) |

______________________________________________________________________

This file is a lightweight registry, not a true standard under `standard-spec.md` — per
`playbook-spec.md` §1, it carries no compliance apparatus of its own, including no `§V`
changelog section. Change history for this registry lives in the repository's own commit log.
