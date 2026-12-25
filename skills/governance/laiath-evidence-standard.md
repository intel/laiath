---
name: laiath-evidence-standard
description: Use when authoring a K-article, SKILL, or PR description that cites external PRs, research papers, or measured numbers. Enforces the evidence quality bar — rejects shallow "follow-up / bugfix / optimization" cards without named files, functions, motivations, and code excerpts. Applies to any LAIATH artifact under `docs/`, `skills/`, or `.laiath/`.
---

# LAIATH Evidence Standard Skill

The non-negotiable evidence bar for any LAIATH citation — upstream PRs, research
papers, or measured numbers.

> "A PR citation without a named file, a named function, a motivation, and a
> code excerpt is a rumor. A benchmark number without hardware, software
> version, and the exact command is a rumor. We do not build on rumors."

LAIATH does not build on rumors. Every K-article in `docs/`, every SKILL
in `skills/`, and every PR description produced by `/laiath:finish-work` must
clear this bar before review.

---

## When to use

- Drafting a K-article under `docs/architecture/`.
- Writing or updating a SKILL in `skills/laiath-*.md`.
- Producing a PR body via `/laiath:finish-work` that references prior art.
- Quoting another project's PR (llama.cpp, vLLM, SGLang, OpenVINO, Ollama).
- Citing a benchmark number in a commit message, design doc, or ADR.
- Referencing a measured speedup or regression in a kernel perf-optimization roll-up.

Concrete triggers: "as shown in llama.cpp PR #9876", "following
arxiv:2501.12345", "we measured 47 tok/s decode on Arc 140V", "this is a
follow-up to PR-#142".

---

## Required fields per upstream PR citation

A citation to any non-LAIATH PR (or any LAIATH PR older than the current
branch) must list all of:

1. **PR URL** — full `https://github.com/<org>/<repo>/pull/<N>` link.
2. **PR title** — copied verbatim, not paraphrased.
3. **Merge state** — one of `open`, `merged`, `closed-unmerged`.
4. **Merge time (UTC)** — ISO 8601 if merged; `n/a` if open/unmerged.
5. **Diff size** — `+X/-Y` lines across the final commit range, not the
   "files changed" count.
6. **Motivation** — 1-2 sentences on the user-visible problem, not
   "performance improvement" or "bugfix". Example: "The K-cache grew unbounded
   on long conversations because eviction skipped pinned entries."
7. **Key implementation summary** — 3-5 sentences naming the files touched,
   the data structure or algorithm changed, and the behavioral delta.
8. **Code excerpt** — one block, ≥5 and ≤30 lines, quoted from the PR diff,
   with the file path as a caption. The excerpt must be the load-bearing
   change, not boilerplate.
9. **Reviewed files list** — bulleted list of every file touched. If the PR
   touches >15 files, list the top 10 by LOC and add "…and N more".
10. **Validation risk or test evidence** — either the PR's own test names +
    pass/fail, or an explicit "no tests added; risk: …" note.

If a field is absent, the citation is not ready. See *Review gate* below.

---

## Required fields per research paper citation

Papers are lower-trust than merged PRs. A paper citation must list:

1. **arXiv ID** — `arXiv:YYMM.NNNNN` format, with version suffix (`v2`).
   Papers without an arXiv mirror need a stable DOI.
2. **Authors** — first author plus "et al.", and institutional affiliation
   if the method is hardware-specific (e.g., "NVIDIA Research", "Intel Labs").
3. **Version** — `v1` / `v2` / `v3`; note the publication date. Cite the
   latest available version.
4. **Claim relevant to LAIATH** — one sentence tying the paper's thesis to
   a concrete LAIATH decision. Example: "supports the choice of paged KV
   layout in `laiath-cache` for long-context workloads."
5. **Method detail level** — one of:
   - `reimplementable` — the paper provides full algorithm, constants, and
     ablations sufficient to reproduce.
   - `thesis-only` — the paper argues a direction but key constants are
     opaque; cannot be reimplemented without experimentation.
   - `empirical-claim` — the paper reports numbers only; no method detail.
6. **Reported numbers** — if the paper cites throughput/latency, copy the
   exact hardware (SKU, generation) and model (name, precision). Numbers on
   H100 do not transfer to Arc 140V and must be labelled as such.
7. **Code release URL** — repo link, or the explicit string `"none"`.
   `"none"` downgrades the evidence to `thesis-only` regardless of the paper
   text.

A paper with `method detail level = empirical-claim` and
`code release = none` is informational only. It cannot justify a LAIATH
architecture change on its own.

---

## Required fields per measured number

Any tok/s, ms, GB/s, accuracy, or quality number that enters a LAIATH doc
must list:

1. **Date** — `YYYY-MM-DD` in the local timezone of the capture.
2. **Git SHA** — 40-char hash of the LAIATH commit (or 12-char abbrev) that
   produced the binary measured.
3. **Hardware** — one of `Arc 140V (Lunar Lake)`, `Arc 140T (Panther Lake)`,
   `other: <SKU + generation>`. Driver version required.
4. **Software versions** — `rustc --version`, oneAPI compiler major.minor,
   GGUF SHA256 of the weight file, tokenizer SHA256 if model-dependent.
5. **Test command** — the exact command line that produced the number,
   including all flags and env vars. Copy-paste, not paraphrase.
6. **Raw output vs derived metric** — if the number is a median of N runs,
   state N and the raw list. If the number is derived (e.g., GB/s from
   bytes ÷ time), show both the raw time and the derivation. See the
   roofline reporting conventions in the `profiling` agent
   (`.claude/agents/profiling.md`).

Numbers missing any field are not citable. They can live in a scratch file
or VTune CSV but cannot enter `docs/`, `skills/`, or a PR body.

---

## Review gate checklist

A citation is NOT ready for merge if:

1. ...the merge-state field says `merged` without a merge time (UTC).
2. ...the motivation says only "performance improvement", "bugfix",
   "optimization", "cleanup", "refactor", or any single generic word.
3. ...the diff-size field reports "several files" or omits `+X/-Y`.
4. ...the code excerpt is boilerplate (imports, comment header, empty
   `match` arms) rather than the load-bearing change.
5. ...a benchmark number has no hardware field, or says only "my machine".
6. ...a benchmark number has no driver/oneAPI version and is ≥ 60 days old
   (driver drift invalidates without re-measurement).
7. ...a paper citation omits the code-release field or gives a dead link.
8. ...the reviewed-files list is "see PR" or "many" rather than enumerated.
9. ...a code excerpt exceeds 30 lines or is shorter than 5 lines (excerpt,
   not wholesale copy; not a single-line quip).
10. ...the git SHA on a measured number is truncated below 12 chars, or
    refers to a branch that has since been force-pushed.

Any single failing item blocks the citation.

---

## Anti-patterns (MUST be rejected)

- **"Follow-up to PR-#142"** with no diff quote and no summary. The reader
  must be able to understand the dependency without opening PR-#142.
- **"Benchmark shows 2.5x speedup"** with no baseline, no hardware, no
  command. This is a rumor.
- **"Paper shows this is optimal"** with no method level — empirical-claim
  papers cannot drive architecture.
- **"See `flash_attn.cpp` for details"** as the entire implementation
  summary. Summarize in the citing doc; the link is a convenience, not the
  content.
- **"Same approach as llama.cpp"** with no PR number and no code excerpt.
  "Same approach" is unfalsifiable.

---

## When to cite vs when to summarize

Cite when:
- the reader cannot reconstruct the decision without seeing the original;
- the number or method is load-bearing for a LAIATH design choice;
- the PR or paper introduced a concept LAIATH reuses (e.g., paged KV,
  speculative decoding variants, expert-parallel scheduling).

Summarize and drop the citation when:
- the idea is textbook (attention mechanism, RoPE basics, Q4_K format per
  GGUF spec). Cite the spec file path (`laiath/crates/laiath-kernels/…`),
  not a paper.
- the citation would be ornamental ("as is well known…"). Delete.

A LAIATH doc with 20 citations and 5 evidence-complete ones is weaker than
a doc with 5 citations and all 5 evidence-complete.

---

## Output contract

Every evidence review ends with this stanza:

- **Problem class**: citation-quality gate
- **What was checked**: [bulleted list of citations reviewed, each as
  `<doc path>:<line>` anchoring the citation]
- **Strongest signal**: [the single most load-bearing citation, or the
  single most egregious failure; quote + location]
- **Current best hypothesis**: [1 sentence — e.g., "doc is ready for merge"
  or "3 citations need code excerpts before re-review", with confidence]
- **Ruled out**: [citations that looked weak but were accepted after
  cross-check, with why]
- **Next step**: [one concrete action — e.g., "add PR-#9876 code excerpt to
  `docs/features/<doc>.md` §3"], whose
- **Production risk**: None / Low / Medium / High, with 1-sentence
  justification (e.g., "Low — the failing citation justifies a benchmark
  number, not a code path; misreading it does not ship a bug")
