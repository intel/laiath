---
name: markdown
description: Markdown syntax and typesetting authoring standards.
---

# Markdown Syntax & Typesetting Standard

> [!CAUTION]
> **CRITICAL-GATE — Avoid irreversible content deletion at deploy time.** Before finishing any
> edit that touches a changelog section, confirm the heading is exactly `## §V — Changelog` (H2,
> em dash) and that it is the last section in the file (§13) — a wrong heading string leaks the
> changelog into the deployed artifact, and a non-final position silently deletes every section that
> follows it. This is the one rule in this standard whose violation destroys real content rather
> than just degrading style: the workspace's deploy filter strips everything from the
> `## §V — Changelog` heading to end-of-file to remove source-only changelogs before they reach
> runtime artifacts, and neither symptom — wrong heading, wrong position — is visible to an
> author proofreading by eye, nor does any automated hook catch either before deploy.
> Satisfied-state signal: `grep -n '^## §V'` returns exactly one match, that match is
> `## §V — Changelog` verbatim, and no non-blank line follows it anywhere in the file.

> [!IMPORTANT]
> This document governs markdown authoring for all files in its scope. Every author bound by this
> standard must comply with both the syntax rules and the typesetting rules. The document itself is
> written to exemplify the rules it defines. This file is self-sufficient for a normal authoring or
> review pass — do NOT load `CHANGELOG.md` or `docs/lang/changelog-archive/` during such a pass. Load them only when (a)
> explicitly asked to explain why a rule exists, or (b) performing a meta-review of this file's own
> amendment history.

______________________________________________________________________

## § 0 — Document Index

Each row maps a section number to its purpose and the authoring context in which it should be read.

| Section                                                        | What it covers                                                                                                                                                                | Read when                                               |
| -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| **§ 1 — Coarse-to-Fine Reading Model**                         | How heading and block hierarchy enables multi-resolution navigation for human and AI readers                                                                                  | Before authoring any file in scope                      |
| **§ 2 — Document Structure**                                   | Heading levels, opening sentences, file naming, document title, table of contents                                                                                             | Authoring a new file or adding sections                 |
| **§ 3 — Typesetting: Spacing, Blank Lines, and Line Wrapping** | When to insert and when to omit blank lines; trailing whitespace and hard breaks; physical line-wrap consistency and span integrity (§3.6)                                    | Before every edit; the most commonly violated rule set  |
| **§ 4 — Paragraph Structure and Prose vs. List**               | One-idea paragraphs; choosing between prose and bullets; joining multiple terms inline without a bare slash (§4.4)                                                            | When deciding how to present a group of related content |
| **§ 5 — Lists**                                                | Markers, tight vs. loose density, nesting depth, lazy numbering                                                                                                               | Authoring or reviewing any list                         |
| **§ 6 — Emphasis**                                             | Bold, italic, code span, strikethrough, and escaping rules; quotation marks vs. code spans (§6.1)                                                                             | Applying any inline formatting                          |
| **§ 7 — Blockquotes and Admonitions**                          | Typed admonition kinds and their correct usage                                                                                                                                | Adding callout notes or warnings                        |
| **§ 8 — Tables**                                               | When to use tables, correct pipe syntax, prose vs. table for interdependent rows, and long-or-dense-table mitigations                                                         | Presenting structured comparative data                  |
| **§ 9 — Code Fences**                                          | Language tags, indented-block prohibition, escaping multi-line shell snippets                                                                                                 | Adding any multi-line code or command                   |
| **§ 10 — Links**                                               | Descriptive link text, internal path style, reference-link placement                                                                                                          | Adding any link                                         |
| **§ 11 — Images**                                              | Alt text, sparing use, when an image is warranted                                                                                                                             | Adding any image                                        |
| **§ 12 — HTML vs. Markdown**                                   | Preferring native markdown syntax over raw HTML                                                                                                                               | Tempted to reach for an HTML tag                        |
| **§ 13 — Changelog Format**                                    | Canonical changelog heading, deploy-strip contract, table format                                                                                                              | Adding or reviewing a changelog section in any file     |
| **§C — Compliance Checklist**                                  | Machine-walkable checks with check IDs and grep patterns                                                                                                                      | Wrap-up quality scan; peer review                       |
| **§P — Prohibited Patterns**                                   | Patterns that are never permitted, with reasons and alternatives                                                                                                              | Before any edit                                         |
| **§R — Remediation Map**                                       | Check-ID → failing file → correct content → fix-owner                                                                                                                         | When a §C check fails                                   |
| **§F — Code of Conduct**                                       | Prescriptive numbered sequence for authoring or editing markdown                                                                                                              | Starting a new file or significant rewrite              |
| **§E — Examples**                                              | Before-and-after pairs for the most commonly violated rules                                                                                                                   | When §C and §P examples are needed                      |
| **§Z — Closing Gate Digest**                                   | Verbatim restatement of this standard's one Critical-Gate cluster: the only rule that can destroy real content at deploy time (§13's changelog heading-and-position contract) | Final check before treating an edited file as compliant |
| **§V — Changelog**                                             | Version history                                                                                                                                                               | Tracking changes                                        |

______________________________________________________________________

## § 1 — Coarse-to-Fine Reading Model

Markdown's heading and block structure defines a navigational hierarchy. Both human readers and
language models use this hierarchy to extract information at different resolutions — from a quick
structural scan all the way down to specific detail. Every typesetting decision in this standard
exists to keep each resolution level independently useful.

| Resolution | Signal                 | Reader action                           |
| ---------- | ---------------------- | --------------------------------------- |
| Document   | H1 + opening paragraph | Identifies the file's purpose and scope |
| Section    | H2 headings            | Navigates to the relevant area          |
| Sub-topic  | H3 headings            | Locates the specific step or concept    |
| Detail     | Body paragraph or list | Reads the actual content                |
| Reference  | Code block or table    | Copies or verifies an exact value       |

**Design principle:** a reader scanning only H2s must understand the document's skeleton without
reading any body text. A reader scanning only H3s within a chosen section must understand that
section's structure. Body paragraphs contain one idea each so both human and model can group
related sentences correctly without visual ambiguity.

This principle drives every spacing, grouping, linking, and list-vs-prose decision in the sections
below.

______________________________________________________________________

## § 2 — Document Structure

### 2.1 Heading Levels

Use ATX-style headings (`#` prefix). Never use setext-style (underline with `===` or `---`).

| Level | Syntax                 | Use for                                   |
| ----- | ---------------------- | ----------------------------------------- |
| H1    | `# Title`              | Document title — one per file             |
| H2    | `## Section`           | Top-level sections within a document      |
| H3    | `### Sub-section`      | Named steps or sub-topics within an H2    |
| H4    | `#### Sub-sub-section` | Nested detail inside an H3; use sparingly |

Rules:

- Never skip levels (e.g., H1 → H3 without H2).
- Always put one blank line before and after every heading.
- Give every heading — including sub-headings — a unique, fully descriptive name rather than a
  generic label repeated under each parent (e.g. `### Foo summary` and `### Bar summary`, not two
  headings both named `### Summary`). Anchor links are generated from heading text, so duplicate
  labels produce ambiguous or colliding anchors.
- Use `______________________________________________________________________` as the visual
  separator between major sections. Do not use `---` — it conflicts with YAML front-matter and
  setext heading detection.

### 2.2 Section Opening Sentences

Every H2 section begins with one or two orientation sentences before any sub-headings, lists, or
code blocks. A heading is a label, not a sentence — the opening paragraph carries the navigational
meaning for readers skimming at the section resolution level.

### 2.3 File Naming and Document Title

Name the file in kebab-case, and make the H1 title match the filename stem as closely as natural
language allows (e.g. `dispatch-context-scoping-standard.md` opens with `# Dispatch Context Scoping
Standard`). Renderers that
generate a page title from the document commonly use the first H1 for that purpose, so a mismatched
title misleads anyone navigating by filename.

Use exactly one H1 per file — it is the document title, not a section heading. Every other heading
in the file is H2 or deeper.

Immediately below the H1, write a one-to-three sentence introduction that orients a reader who has
never seen the file before: what the document governs, and why it exists. Do not assume the reader
has read any other file first.

### 2.4 Table of Contents

For any file long enough that its headings do not fit on one screen, provide a document index (see
§0 of this file for the pattern) immediately after the opening introduction and before the first H2
section. Place it there — not at the end of the file and not before the introduction — because a
reader (or a screen reader, which announces content in document order) should get one to three
orienting sentences before being handed a list of section links.

Do not rely on a renderer-generated table of contents as a substitute for the introduction; the two
serve different resolutions per §1 — the introduction states purpose, the index states structure.

______________________________________________________________________

## § 3 — Typesetting: Spacing, Blank Lines, and Line Wrapping

Blank lines are **semantic**, not decorative. Each blank line signals to both the renderer and the
reader that a new thought or block begins. Inserting blank lines without a semantic reason creates
visual noise, breaks paragraph grouping, and multiplies navigational anchors beyond what the content
actually warrants.

### 3.1 When to Insert a Blank Line

Insert **exactly one** blank line in these situations:

- Before and after every heading (H2, H3, H4).
- Between two paragraphs that express different ideas.
- Before and after every code block, table, or blockquote.
- Before and after every horizontal rule.
- Between list items that each contain multiple sentences or sub-blocks (loose list — see §5.2).

### 3.2 When NOT to Insert a Blank Line

Do **not** insert blank lines in these situations:

- Between consecutive items in a tight list.
- Between a heading and the first sentence below it.
- Between a lead-in sentence and the list it introduces.
- Inside a code block or table.
- Between two wrapped lines that form a single continuous sentence.

### 3.3 Paragraph Grouping

A paragraph is a cluster of sentences that share one idea. Use blank lines to mark where one idea
ends and another begins — not to add visual breathing room between every line.

Sentences sharing one idea stay together without blank lines between them. Blank lines appear only
when the idea changes. See §E.1 for a concrete before-and-after demonstration.

### 3.4 Spacing Around Lists

A lead-in sentence and the list it introduces are one unit. Do not insert a blank line between them
unless your specific renderer requires it for correct list parsing. See §E.2 for a before-and-after
pair.

### 3.5 Trailing Whitespace and Hard Line Breaks

Never leave trailing whitespace at the end of a line. Some parsers interpret two trailing spaces as
a forced line break, but the whitespace is invisible in source, easy to strip accidentally, and
commonly flagged by editor auto-formatters — so a reader cannot tell by looking whether a break
was intended.

When a forced line break is genuinely needed inside a paragraph, use a single trailing backslash
instead, and use it sparingly. Prefer restructuring into two paragraphs (a blank line) over forcing
a break inside one.

### 3.6 Physical Line Wrapping

Wrap prose paragraphs and multi-sentence list items at a consistent column width across the whole
file — **100 characters**, matching this standard's own source. Do not mix hard-wrapped and
unwrapped (one-physical-line) prose within the same document; pick the wrap width once per file and
apply it to every paragraph and loose-list item. The physical break is decorative, exactly like the
ambient word-wrap in a text editor — it carries no semantic weight and never ends a thought early
(§3.3 still governs where the *idea* ends); the rule exists for authoring consistency, span
integrity, and line-anchored tooling fidelity (`grep -n`, line-ranged file access, `git diff`), not
for rendered output, since CommonMark treats a soft line break as a space either way.

Rules:

- Never break a physical line **inside** an inline span — bold, italic, code span, or link. If the
  wrap column would fall inside a span, move the break to before the span starts instead, even if
  that leaves a short line.
- Prefer breaking at a sentence boundary over a clause boundary, and a clause boundary over an
  arbitrary word boundary, when more than one break point is available near the target column.
- A `**bold**` lead-in phrase (e.g. a bolded rule name opening a bullet) should fit on the bullet's
  first physical line whenever reasonably short. If it cannot, restate the bullet so the bold
  phrase stands alone on its own line, with the explanation wrapping freely below it — do not let
  the bold span itself straddle the break.
- Tables, code fences, YAML front matter, headings, and any URL or path are exempt: none of these
  can be wrapped without corrupting their syntax, and headings are single-line by §2.1.
- When editing a file authored before this rule existed, normalize the **entire file** in one pass
  rather than wrapping only the lines you touch — partial normalization recreates the exact mixed
  state this rule exists to prevent.

______________________________________________________________________

## § 4 — Paragraph Structure and Prose vs. List

### 4.1 One Idea Per Paragraph

Each paragraph expresses exactly one idea. If a paragraph can be split into two that each stand
alone, split it. If two paragraphs cannot stand alone separately, merge them.

Practical test: write a one-sentence summary of the paragraph. If the summary requires "and also",
the paragraph contains two ideas and must be split at that boundary.

### 4.2 Choosing Between Prose and Bullets

Use **prose paragraphs** when:

- Ideas are causally connected ("because", "therefore", "which means that").
- The content is a narrative or explanation that loses meaning when fragmented into bullets.
- There are fewer than three items and they are not parallel in grammatical structure.

Use **bullet lists** when:

- Three or more items share the same syntactic role (all steps, all options, all examples).
- Items are parallel — each begins with the same grammatical form.
- The reader will scan for a specific item rather than read top-to-bottom.

> [!NOTE]
> A one-item bullet list is almost always wrong. Convert it to a prose sentence instead.

### 4.3 Nesting Depth

Limit list nesting to two levels. Three levels is a strong signal that the structure needs headings
instead of deeper indentation. See §P for the prohibited pattern and §E.3 for an example.

### 4.4 Joining Multiple Terms Inline

When a sentence must reference two or more related terms, identifiers, or section markers together,
do not join them with a bare slash (`SID-004/005/006`, `Critical-Gate/Structural/Reference-Detail`).
A slash-joined run of identifier-shaped tokens is visually indistinguishable from a file path, which
risks a false-positive finding against automated path-reference audits — those scanners key on
exactly this shape — and it forces a reader to guess whether the slash means
"and," "or," or "versus" from context alone.

Choose the joining form by the actual logical relationship, not by habit:

- Use **`and`** when every item applies together (e.g., "§C, §P, §R, §F, §E, and §V").
- Use **`or`** when exactly one item applies, or the items are alternatives (e.g., "standard,
  fragment, or no-header").
- Use **a hyphen** to form a single compound noun or adjective out of two terms that are always
  invoked as one unit (e.g., "before-and-after," "Reference-Detail," "pass-or-fail").
- Use **a bulleted list** (§5) once there are three or more items and each deserves its own
  explanation, rather than a single dense inline run.

The one exception is a short, universally recognized abbreviation that is not itself an enumeration
of separate terms — `I/O`, `w/o` — which reads as one lexical unit, not two joined items.

______________________________________________________________________

## § 5 — Lists

### 5.1 Markers and Numbering

Rules for list marker selection:

- **Unordered:** use `-` as the marker. Do not use `*` or `+`.
- **Ordered:** use `1.` for all items (let the renderer auto-number), or explicit numbers when the
  order itself is a named reference (e.g., "see step 3").
- **Task:** `- [ ]` unchecked, `- [x]` checked.

### 5.2 Tight vs. Loose Lists

A **tight list** has no blank lines between items. Use it when items are short (one sentence or
less) and closely related. The absence of blank lines signals that the items form a single cluster.

A **loose list** has one blank line between each item. Use it when items contain multiple sentences,
sub-lists, or code blocks. The blank lines signal that each item is a self-contained block.

Do not mix tight and loose in the same list. If any item needs a blank line, all items in that list
get one.

### 5.3 Nested Lists

Nested lists use 2-space indentation per level:

```markdown
- Parent item
  - Child item A
  - Child item B
- Second parent item
```

### 5.4 Lazy Numbering for Long Lists

For an ordered list that is long or likely to be reordered later, number every item `1.` and let the
renderer compute the displayed sequence. This avoids renumbering every subsequent line in a diff
when an item is inserted, removed, or reordered.

For a short list that is not expected to change, prefer fully numbered items (`1.`, `2.`, `3.`) —
it reads more naturally in source and the maintenance cost of renumbering is negligible.

______________________________________________________________________

## § 6 — Emphasis

| Style             | Syntax       | Use for                                           |
| ----------------- | ------------ | ------------------------------------------------- |
| **Bold**          | `**text**`   | Key terms, required elements, warnings            |
| *Italic*          | `*text*`     | Titles, filenames inline, light emphasis          |
| `Code`            | `` `code` `` | Inline code, file paths, commands, literal values |
| ~~Strikethrough~~ | `~~text~~`   | Deprecated or removed items                       |

Rules:

- Use backtick code spans for all file paths, function names, and command invocations — never
  italics.
- Bold is for structural emphasis that must not be missed; avoid overuse.
- Do not combine bold and italic (`***text***`) except where both layers of meaning genuinely apply.
- Wrap any literal string that markdown could otherwise misinterpret as syntax — an example glob,
  a fake path, a URL you do not want auto-linked — in a code span. The code span escapes it and
  documents that it is a literal value at the same time.

### 6.1 Quotation Marks vs. Code Spans

A code span and a straight quotation mark answer two different questions, and conflating them
either under-marks a literal value or double-marks it redundantly.

- A **backtick code span** (`` `value` ``) answers "is this a literal value, file path,
  identifier, or command?" Use it for anything that names a concrete thing in the system, per the
  table above.
- **Straight double quotes** (`"like this"`) answer a different question: "is this an exact quoted
  string — a title, a spoken or written phrase, an exact heading string, or a sentence being
  cited — inside ordinary prose?" Double quotes are the default quoting mark.
- **Straight single quotes** (`'like this'`) are used only when nesting a second quoted phrase
  inside an outer double-quoted one (e.g., `"the heading reads 'Section 3' verbatim"`). A
  standalone single-quoted phrase with no enclosing double quotes is converted to double quotes.

Do not stack both systems on the same value — wrapping an already-backtick-quoted value in
straight quotes as well (`` `"release"` ``) is a duplicate-marker defect, not stricter marking. Pick
the one marker the value actually needs: a code span for a literal system value, straight quotes
for a quoted phrase in prose, never both on the same span.

A value that is neither a system literal nor a quoted phrase — an ordinary word given informal
emphasis — needs neither marker. Reaching for quotation marks "just to be safe" scare-quotes a
word that needs no marking at all; use bold or italic (above) for genuine emphasis, or leave the
word unmarked.

______________________________________________________________________

## § 7 — Blockquotes and Admonitions

Use `>` for admonitions and callout notes. GitHub-flavored markdown supports four typed admonition
kinds, each with a distinct severity:

```markdown
> [!NOTE]
> Supplemental information — optional reading or tip.

> [!IMPORTANT]
> A requirement that is easily overlooked but must not be skipped.

> [!WARNING]
> Moderate warning — something worth double-checking.

> [!CAUTION]
> High risk — wrong action may cause data loss or irreversible state.
```

| Type           | Use when                                                                           |
| -------------- | ---------------------------------------------------------------------------------- |
| `[!NOTE]`      | Supplemental information, optional reading, tips                                   |
| `[!IMPORTANT]` | Non-obvious mandatory requirement; often precedes a gate or check                  |
| `[!WARNING]`   | Moderate risk of error; reader should pause and verify                             |
| `[!CAUTION]`   | High risk; wrong action may cause data loss, bypassed hooks, or irreversible state |

Admonitions are block-level elements. Always surround them with blank lines above and below.

______________________________________________________________________

## § 8 — Tables

Use pipe tables for structured data. Always include the separator row with at least three dashes per
column. Escape pipe characters inside cells with `\|`.

Use a table when three or more items share two or more attributes; the grid makes comparison
immediate. Do not use a table for a single-attribute list — use bullets instead. A table with
mostly empty or repeated cells, or with only one or two rows, is usually a sign the same
information would read better as a list with sub-bullets.

Keep cell content short — markdown provides no way to wrap text inside a cell across multiple
lines. When a cell would otherwise need a long URL, use a reference-style link (§10.3) so the cell
holds only the link text and the destination lives below the table.

### 8.1 Prose vs. Table for Interdependent Rows

A table row should stand alone — a reader must understand it without reading any other row. Once
understanding one row depends on another (an exception, a cross-reference, a "never both" constraint
between two entries), that content is relational rather than tabular, and compressing it into a cell
buries the relationship instead of stating it.

For interdependent content, use a short table for orientation only, then give each item its own
subsection for the actual rules, exceptions, and cross-references as prose. This keeps the grid's
scannability for a quick lookup while letting conditional logic be stated as explicit, attributable
sentences instead of a run-on cell.

### 8.2 Long or Dense Tables

Cell density and cross-row relationships degrade parsing more than row count alone. A long table of
short, uniform, independent cells reads more reliably than a short table with paragraph-length,
interdependent cells.

Where a table must be long, apply these mitigations:

- Keep cells short and uniform; move any multi-clause content into linked prose instead of a cell.
- Repeat the header row every 15-20 rows in a genuinely long table so column meaning stays anchored
  locally instead of relying on a distant header.
- Place the rows with the most cross-references near the top or bottom of the table, not buried in
  the middle.
- For content that must be parsed with high fidelity, prefer a stricter serialization than markdown
  pipes — for example a fenced block of key-value lines per row — since there is no ambiguous
  delimiter to desync.

______________________________________________________________________

## § 9 — Code Fences

Use fenced code blocks (triple backtick) for all multi-line code, commands, and structured text.
Always specify a language tag immediately after the opening fence.

| Tag        | Use for                         |
| ---------- | ------------------------------- |
| `bash`     | Shell commands                  |
| `python`   | Python code                     |
| `json`     | JSON payloads                   |
| `yaml`     | YAML content                    |
| `markdown` | Markdown examples               |
| `text`     | Plain text output, log excerpts |

Rules:

- Never use indented code blocks (4-space indent). Always use fenced blocks.
- Command examples in skill files always use `"{{python_exe}}"` — never a bare `python` or
  hardcoded path.
- Code blocks are block-level: always surround them with blank lines above and below.
- For a shell snippet meant to be copied and pasted as one command, escape line-internal newlines
  with a trailing backslash rather than letting the line run long — this keeps the snippet
  directly pasteable into a terminal.
- When a code block sits inside a list item, indent the opening and closing fence to match the list
  item's content indentation so the block stays part of that item instead of closing the list.

______________________________________________________________________

## § 10 — Links

Links are read by scanning, not by reading every word around them, so the destination and the link
text both have to carry meaning on their own.

### 10.1 Descriptive Link Text

Never use "here", "link", "click here", or the bare URL as the visible link text — none of those
tell a scanning reader what they'll get. Write the sentence naturally first, then wrap the most
relevant phrase in the link.

### 10.2 Path Style for Internal Links

Link to other in-scope markdown files with an explicit path rather than a fully-qualified URL, and
prefer a same-directory relative path or a root-relative path over a long chain of `../../..`
segments — the latter breaks as soon as either file moves.

### 10.3 Reference-Style Links

For a long URL, or the same URL used more than once in a section, split the link text from its
destination using reference-link syntax (`[text][ref]` with `[ref]: url` defined separately). This
keeps the destination out of the reading flow. Do not use reference syntax for a short link used
once — inlining it is simpler and reference syntax only pays off once the destination is genuinely
long or repeated.

Place a reference definition immediately before the next heading, at the end of the section where it
is first used — treat it like a footnote for that section, not for the whole document. The one
exception: a reference used across more than one section belongs at the end of the file, so it
survives a later reorder of the sections that use it.

______________________________________________________________________

## § 11 — Images

Use an image only when showing is genuinely clearer than describing — for example, a UI element
that is easier to point at than to name. Prefer simple, focused screenshots over dense composite
images.

Every image needs alt text that conveys the same information the image conveys, because a reader
using a screen reader, or viewing the raw source, gets nothing from the image itself. Empty alt
text (`![]()`) is only acceptable for a purely decorative image that carries no information.

______________________________________________________________________

## § 12 — HTML vs. Markdown

Prefer native markdown syntax over raw HTML wherever markdown can express the same thing. Every HTML
tag embedded in a markdown file is a small loss of portability: some renderers show it as literal
text instead of rendering it, and it is harder to scan in source than markdown syntax.

Reach for HTML only when markdown genuinely cannot express the structure needed — for example, a
table cell that must contain a line break. Before doing so, check whether restructuring the content
(a list instead of a table, two short sentences instead of a forced `<br>`) removes the need
entirely.

______________________________________________________________________

## § 13 — Changelog Format

Every markdown file in this workspace uses a single canonical changelog heading:
the `## §V — Changelog` heading (H2, em dash between `V` and `Changelog`) is the sole accepted
form. This exact heading is what `git ai-setup-skills` matches in its deploy filter to remove
source-only changelog sections before they reach runtime artifacts (token waste).

Rules:

- **Heading form.** MUST be `## §V — Changelog` (H2, em dash). Variants such as
  `### E.3 — Changelog`, `### D.3 — Changelog`, or any non-`§V` numbering will NOT match the
  deploy strip filter and will leak the changelog into the deployed file.
- **Final section.** The changelog MUST be the last section in the file. The deploy filter removes
  from the heading to EOF; positioning it anywhere else would delete all subsequent content.
- **Table format.** The section body is a pipe table with columns (from left): Version, Date,
  Changes. See this standard's own `## §V — Changelog` for the canonical example.

______________________________________________________________________

## §C — Compliance Checklist

Run this checklist against any file in scope to verify compliance with this standard.

### Heading structure

| Check-ID | Applies-when                             | Grep / structural check                                                                       | Correct state                                                   |
| -------- | ---------------------------------------- | --------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| C-H01    | Always                                   | Scan for lines matching `^={3,}$` or `^-{3,}$` immediately after a non-blank text line        | Zero matches — no setext-style headings present                 |
| C-H02    | Always                                   | Walk the heading sequence; flag any jump where next level > previous level + 1                | No heading level is skipped anywhere in the file                |
| C-H03    | Always                                   | For each `^#{1,4} ` line: check that the preceding line and the following line are both blank | Every heading is surrounded by exactly one blank line           |
| C-H04    | Always                                   | Count lines matching `^# ` (H1)                                                               | Exactly one H1 per file                                         |
| C-H05    | Any file with 2+ H3s under different H2s | Compare H3 and H4 heading text across sibling sections for exact duplicates                   | Zero duplicate heading strings across different parent sections |

### Spacing and blank lines

| Check-ID | Applies-when                                          | Grep / structural check                                                                                                                                                                                             | Correct state                                                                                  |
| -------- | ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| C-SP01   | Any list present                                      | In each list block, scan for a blank line between two consecutive list-item lines                                                                                                                                   | Tight lists have zero blank lines between items; loose lists are consistently loose throughout |
| C-SP02   | Any list present                                      | Scan for `\n\n^[-1]` (blank line followed by list item) where the preceding non-blank line is a prose sentence, not a heading or rule                                                                               | Zero matches — no blank line separates a lead-in sentence from its list                        |
| C-SP03   | Always                                                | `\n{3,}` (three or more consecutive newlines = two or more blank lines)                                                                                                                                             | Zero matches — no double blank lines anywhere in the file                                      |
| C-SP04   | Always                                                | Scan for trailing spaces at end of line: ` +$`                                                                                                                                                                      | Zero matches, except a single trailing backslash used deliberately for a forced line break     |
| C-SP05   | File contains 2+ prose paragraphs or loose-list items | Measure the physical line length distribution of prose lines (excluding code fences, tables, headings); flag if lines wrapped near ~100 chars and unwrapped lines exceeding that width both appear in the same file | One wrap convention used consistently file-wide, per §3.6                                      |

### List rules

| Check-ID | Applies-when     | Grep / structural check                                                      | Correct state                                                                        |
| -------- | ---------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| C-L01    | Any list present | `^\* ` or `^\+ `                                                             | Zero matches — unordered lists use `-` only                                          |
| C-L02    | Any nested list  | Lines with 4 or more leading spaces immediately before a `-` or `1\.` marker | Zero matches — nesting depth does not exceed 2 levels (max 2-space indent per level) |
| C-L03    | Any list present | List blocks where the total item count is exactly 1                          | Zero one-item unordered lists — each is converted to a prose sentence                |

### Emphasis and code spans

| Check-ID | Applies-when                         | Grep / structural check                                                                                                                             | Correct state                                                        |
| -------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| C-EM01   | Any inline emphasis                  | Scan for `\*[^*]+\*` or `_[^_]+_` wrapping a token that contains `/`, `.md`, `.py`, or a command name                                               | Zero matches — file paths and commands use backtick code spans       |
| C-EM02   | Any bold                             | Scan for `\*\*` used on a word that is not a key term, required element, or warning                                                                 | Zero decoration-only bold instances                                  |
| C-EM03   | Any bold, italic, code, or link span | For each inline span delimiter pair (`**`, `*`, `` ` ``, `[...]`), confirm the opening and closing delimiter occur on the same physical source line | Zero spans whose delimiters straddle a physical line break, per §3.6 |

### Term joining and quotation marks

| Check-ID | Applies-when                                     | Grep / structural check                                                                                                       | Correct state                                                                         |
| -------- | ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| C-TJ01   | Any inline mention of 2+ identifier-shaped terms | For each `/` outside a code span, URL, or table-drawn path column, confirm it denotes a real filesystem path, not a term list | Zero non-path slash-joins; term lists use `and`, `or`, a hyphen, or bullets, per §4.4 |
| C-QT01   | Any straight-quoted value                        | Scan for a backtick span immediately adjacent to a straight quote wrapping the same value (`` `"text"` ``)                    | Zero matches — a value is a code span or straight-quoted, never both                  |
| C-QT02   | Any single-quoted phrase                         | Confirm each `'...'` sits inside an enclosing `"..."`                                                                         | Zero standalone single-quoted phrases with no enclosing double quotes                 |
| C-QT03   | Any straight-double-quoted word or phrase        | Confirm the quoted content is an actual cited title, heading string, or phrase — not an ordinary word marked for emphasis     | Zero scare-quoted ordinary words; use bold or italic (§6), or no marking, instead     |

### Code fences

| Check-ID | Applies-when   | Grep / structural check                                                                               | Correct state                                             |
| -------- | -------------- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| C-CF01   | Any code fence | ```` ``` ```` followed immediately by a newline or whitespace only (no language tag on the same line) | Zero matches — every opening fence carries a language tag |
| C-CF02   | Always         | Lines with exactly 4 leading spaces that are not inside a list block                                  | Zero matches — no indented code blocks                    |

### Changelog format

| Check-ID | Applies-when | Grep / structural check                                                                    | Correct state                                                               |
| -------- | ------------ | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------- |
| C-CL01   | File has §V  | First heading matching `^#{1,6}\s+§V\b` does NOT exactly equal `## §V — Changelog`         | Heading is `## §V — Changelog` (H2, em dash, no leading or trailing spaces) |
| C-CL02   | File has §V  | Any content (non-whitespace lines) exists after the `## §V — Changelog` heading            | Zero matches — changelog is the final section                               |
| C-CL03   | File has §V  | Section body does not contain a pipe table with at least three columns and a separator row | Pipe table with Version, Date, Changes columns and `---`                    |

### Links and images

| Check-ID | Applies-when             | Grep / structural check                                                                                                                           | Correct state                                                                                             |
| -------- | ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| C-LK01   | Any markdown link        | Scan link text for `\[(here\|link\|click here)\]` (case-insensitive), or link text identical to its own URL                                       | Zero matches — link text is descriptive per §10.1, never "here"/"link"/"click here", and never a bare URL |
| C-LK02   | Any bare URL             | Scan for `https?://\S+` that is not wrapped in `[]()`, ` ` \`\`, or `<>`                                                                          | Zero matches — every URL is a proper link, code span, or autolink                                         |
| C-LK03   | Any reference-style link | Confirm each `[ref]:` definition sits immediately before the next `## ` heading following its first use, or at end-of-file if used in 2+ sections | Definition placed per §10.3                                                                               |
| C-IMG01  | Any image                | Scan for `!\[\]\(` (empty alt text)                                                                                                               | Zero matches, unless the image is confirmed purely decorative                                             |

### HTML usage

| Check-ID | Applies-when | Grep / structural check                                               | Correct state                                                        |
| -------- | ------------ | --------------------------------------------------------------------- | -------------------------------------------------------------------- |
| C-HT01   | Always       | Scan for raw HTML block tags: `<div`, `<br`, `<span`, `<table`, `<p>` | Zero matches, unless markdown genuinely cannot express the structure |

### Index registration

| Check-ID | Applies-when                                             | Check                                                                 | Correct state                                                    |
| -------- | -------------------------------------------------------- | --------------------------------------------------------------------- | ---------------------------------------------------------------- |
| C-I01    | File lives under `docs/standards/` | File appears in `docs/standards/INDEX.md` table | Row present with correct type (standard, fragment, or no-header) |

______________________________________________________________________

## §P — Prohibited Patterns

Each pattern in this table is unconditionally banned; the table states why it is harmful and what
to use instead.

| Pattern                                                                                   | Reason                                                                                                                                                                               | Correct alternative                                                                                   |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| Setext heading (`===` or `---` underlines)                                                | Conflicts with YAML front-matter and setext detection; not portable across parsers                                                                                                   | Use ATX `#` prefix headings                                                                           |
| More than one H1 in a single file                                                         | Breaks the single-title convention that renderers use to derive a page `<title>`                                                                                                     | Use one H1 as the document title; every other heading is H2 or deeper                                 |
| Duplicate sub-heading text across sibling sections                                        | Anchor links are generated from heading text; duplicates create ambiguous or colliding anchors                                                                                       | Make every heading, including sub-headings, unique and self-descriptive                               |
| `*` or `+` as unordered list marker                                                       | Inconsistent across parsers; `*` conflicts with bold emphasis scanning                                                                                                               | Use `-` for all unordered list items                                                                  |
| Blank line between every bullet item regardless of content length                         | Creates loose-list rendering for content that is semantically tight; inflates visual weight and destroys the grouping signal                                                         | Insert blank lines between list items only when items are multi-sentence blocks                       |
| Blank line between a lead-in sentence and its list                                        | Visually severs the list from its introduction, creating two separate navigational anchors out of one unit                                                                           | Remove the blank line; the lead-in and list are one block                                             |
| Two or more consecutive blank lines                                                       | No semantic meaning at that multiplicity; creates uneven vertical rhythm without adding structure                                                                                    | Use at most one blank line to separate any two blocks                                                 |
| Trailing whitespace at end of line                                                        | Invisible in source; easy to strip accidentally; ambiguous as to whether a line break was intended                                                                                   | Omit trailing spaces; use a single trailing backslash for a deliberate break                          |
| Mixed hard-wrap and unwrapped prose within one file                                       | Produces inconsistent diff granularity and inconsistent line-anchored-tool precision across otherwise-equivalent content                                                             | Pick one wrap column per file (100 chars, matching this standard) and apply it file-wide, per §3.6    |
| An inline emphasis, code, or link span whose delimiters cross a physical line break       | Legal per CommonMark but harder to audit visually and by span-matching tooling than a self-contained span                                                                            | Move the line break to before the span, or restate so the span's lead-in stands alone on its own line |
| Bare slash joining 2+ non-path terms or identifiers (e.g. `pass/fail`, `SID-004/005/006`) | Visually indistinguishable from a file path; risks a false-positive audit finding and leaves the reader guessing whether it means "and," "or," or "versus" | Join with `and`, `or`, a hyphen, or a bulleted list, chosen by the actual relationship (§4.4)         |
| A backtick-wrapped value additionally wrapped in straight quotes (`` `"release"` ``)       | Duplicate marking — the code span already supplies all the quoting the value needs                                                                                                   | Keep the code span; drop the straight quotes                                                          |
| A standalone single-quoted phrase with no enclosing double quotes                         | Breaks the default-to-double, nested-single quoting order (§6.1); ambiguous whether it is a Python-style literal or a typo                                                           | Convert to straight double quotes unless it is genuinely nested inside an outer double-quoted phrase  |
| Scare-quoting an ordinary word for casual emphasis                                        | The word is neither a code-span literal nor a cited phrase; quotes here add doubt about literalness instead of emphasis                                                              | Use bold or italic (§6) for genuine emphasis, or leave the word unmarked                              |
| Code fence without a language tag                                                         | Prevents syntax highlighting and machine identification of code type; fails C-CF01                                                                                                   | Add the appropriate language tag from §9 immediately after ```` ``` ````                              |
| 4-space indented code block                                                               | Rendering is parser-dependent; not recognised as code in all environments                                                                                                            | Use fenced blocks with triple backtick and a language tag                                             |
| One-item unordered list                                                                   | A single bullet conveys no enumeration; it imposes list chrome on a simple sentence                                                                                                  | Convert to an inline sentence in the surrounding paragraph                                            |
| List nesting deeper than two levels                                                       | Third-level nesting signals structural complexity better expressed with H3 or H4 headings                                                                                            | Restructure with sub-section headings                                                                 |
| Heading level skip (e.g., H1 → H3 without H2)                                             | Breaks the coarse-to-fine navigational hierarchy; a reader scanning H2s sees a structural gap                                                                                        | Insert the missing intermediate heading level                                                         |
| Link text of "here", "link", "click here", or a bare URL                                  | Tells a scanning reader nothing about the destination; wastes the one visual cue links provide                                                                                       | Write the sentence naturally, then wrap the relevant phrase in the link                               |
| Unwrapped bare URL in prose                                                               | Ambiguous whether it is a literal string or an active link; not scannable as either                                                                                                  | Wrap it as `[descriptive text](url)`, a code span, or a `<url>` autolink                              |
| Empty image alt text on a non-decorative image                                            | A reader using a screen reader, or the raw source, gets no information from the image at all                                                                                         | Add alt text describing what the image conveys                                                        |
| Raw HTML block tag where markdown can express the same structure                          | Reduces portability; some renderers show the tag as literal text instead of rendering it                                                                                             | Use the native markdown equivalent; reserve HTML for cases markdown cannot express                    |
| Non-canonical changelog heading (e.g., `### E.3 — Changelog`)                             | Won't match the deploy strip filter; leaks source-only changelog into runtime artifact                                                                                               | Use `## §V — Changelog` (H2, em dash) per §13                                                         |

______________________________________________________________________

## §R — Remediation Map

When a §C check fails, locate the check ID here to find the exact correction and the responsible
fix-owner.

| Check-ID | Failing file                                                                                 | Correct content                                                                                                                           | Fix-owner   |
| -------- | -------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ----------- |
| C-H01    | Any in-scope `.md` file containing setext headings                                           | Replace `text\n===` with `# text`; replace `text\n---` with `## text`                                                                     | file-author |
| C-H02    | Any in-scope `.md` file with a heading level skip                                            | Insert the missing intermediate heading between the skipped levels                                                                        | file-author |
| C-H03    | Any in-scope `.md` file where a heading lacks a surrounding blank line                       | Add one blank line immediately before and after the heading line                                                                          | file-author |
| C-H04    | Any in-scope `.md` file with more than one H1                                                | Demote every H1 after the first to H2 (or deeper) and re-check the heading sequence for skips                                             | file-author |
| C-H05    | Any in-scope `.md` file with duplicate sub-heading text under different parents              | Rename each duplicate to include its parent topic (e.g. `### Foo summary`, `### Bar summary`)                                             | file-author |
| C-SP01   | Any in-scope `.md` file with a tight list that contains blank lines between items            | Remove blank lines between items; verify all items are single-sentence before doing so                                                    | file-author |
| C-SP02   | Any in-scope `.md` file with a blank line between a lead-in sentence and its list            | Delete the blank line separating the lead-in from the first list item                                                                     | file-author |
| C-SP03   | Any in-scope `.md` file containing two or more consecutive blank lines                       | Collapse each occurrence to a single blank line                                                                                           | file-author |
| C-SP04   | Any in-scope `.md` file with trailing whitespace                                             | Strip trailing spaces; replace with a trailing backslash only where a hard break is intended                                              | file-author |
| C-SP05   | Any in-scope `.md` file mixing wrap conventions                                              | Re-wrap every prose paragraph and loose-list item to the file's chosen column width (§3.6); do not touch tables, code fences, or headings | file-author |
| C-EM03   | Any in-scope `.md` file with a span split across a physical line break                       | Move the line break to before the span, accepting a short line if needed, or restate so the span's lead-in stands alone                   | file-author |
| C-TJ01   | Any in-scope `.md` file with a bare-slash term list                                          | Rewrite using `and` or `or` for the conjunctive or disjunctive case, a hyphen for a fixed compound noun, or a bulleted list for 3+ items  | file-author |
| C-QT01   | Any in-scope `.md` file with a backtick span also wrapped in straight quotes                 | Drop the straight quotes; keep the code span alone                                                                                        | file-author |
| C-QT02   | Any in-scope `.md` file with a standalone single-quoted phrase                               | Convert to straight double quotes, unless genuinely nested inside an outer double-quoted phrase                                           | file-author |
| C-QT03   | Any in-scope `.md` file scare-quoting an ordinary word                                       | Remove the quotes; use bold or italic (§6) if emphasis is genuinely needed                                                                | file-author |
| C-L01    | Any in-scope `.md` file using `*` or `+` as list markers                                     | Replace all `* ` and `+ ` markers with `- `                                                                                               | file-author |
| C-L02    | Any in-scope `.md` file with list nesting deeper than two levels                             | Refactor third-level items into a new H3 or H4 sub-section                                                                                | file-author |
| C-L03    | Any in-scope `.md` file containing a one-item unordered list                                 | Convert the single bullet to a prose sentence in the surrounding paragraph                                                                | file-author |
| C-EM01   | Any in-scope `.md` file using italic spans for file paths or commands                        | Replace `*path*` or `_path_` with `` `path` ``                                                                                            | file-author |
| C-CF01   | Any in-scope `.md` file with a code fence missing a language tag                             | Add the appropriate tag from §9 immediately after the opening ```` ``` ````                                                               | file-author |
| C-CF02   | Any `docs/standards/*.md` file containing 4-space indented code blocks | Convert to a fenced block with ```` ``` ```` opening, a language tag, and ```` ``` ```` closing                                           | file-author |
| C-LK01   | Any in-scope `.md` file with non-descriptive link text                                       | Rewrite the surrounding sentence naturally, then wrap the relevant phrase in the link                                                     | file-author |
| C-LK02   | Any in-scope `.md` file with an unwrapped bare URL                                           | Wrap the URL as a link with descriptive text, a code span, or a `<url>` autolink                                                          | file-author |
| C-LK03   | Any in-scope `.md` file with a misplaced reference-link definition                           | Move the definition to immediately before the next heading after its first use (or end-of-file if used in multiple sections)              | file-author |
| C-IMG01  | Any in-scope `.md` file with an empty, non-decorative image alt attribute                    | Add alt text that conveys what the image shows                                                                                            | file-author |
| C-HT01   | Any in-scope `.md` file with an avoidable raw HTML block tag                                 | Replace with the native markdown equivalent; keep HTML only where markdown cannot express it                                              | file-author |
| C-CL01   | Any in-scope `.md` file with a non-canonical changelog heading                               | Replace heading with `## §V — Changelog` (H2, em dash)                                                                                    | file-author |
| C-CL02   | Any in-scope `.md` file with content after the changelog heading                             | Move changelog to the last section in the file                                                                                            | file-author |
| C-CL03   | Any in-scope `.md` file where §V body is not a pipe table                                    | Add a pipe table with at least three columns (Version, Date, Changes) and a separator row                                                 | file-author |

______________________________________________________________________

## §F — Code of Conduct

Prescriptive sequence for authoring a new markdown file or significantly rewriting an existing one:

01. **Read §1.** Understand the coarse-to-fine hierarchy before writing any content (§1). Decide
    which heading levels the document will use and sketch the H2 skeleton before filling in any
    body.

02. **Write the H1 and opening paragraph.** Name the file in kebab-case and match the H1 to the
    filename stem (§2.3). The opening paragraph states the document's purpose in one or two
    sentences (§2.2). It must be meaningful at the document resolution level without requiring the
    reader to enter any section body.

03. **Write all H2 headings.** Complete the skeleton before filling body content. Verify no level
    is skipped (§2.1), and that no heading text — including sub-headings — duplicates another
    under a different parent (§2.1). Confirm each H2 title names a topic, not a generic label.
    Add a document-index table after the introduction if the file is long enough to warrant one
    (§2.4).

04. **Write one opening sentence per H2 section** before adding any H3, list, or code block inside
    that section (§2.2). This sentence anchors the reader at the section resolution level.

05. **Write body content block by block.** Apply §3 (blank lines, trailing whitespace) as each
    block is added. Apply §4 (paragraph grouping and prose vs. list) before deciding how to
    present each group of content. Apply §5 (list rules), §6 (emphasis), §7 (admonitions), §8
    (tables), and §9 (code fences) for each relevant element.

06. **Check every list.** For each list: confirm `-` marker (§5.1), confirm the tight vs. loose
    decision is correct and consistent within the list (§5.2), confirm no lead-in sentence is
    separated from the list by a blank line (§3.4), confirm nesting does not exceed two levels
    (§4.3), and use lazy numbering for any long or reorder-prone ordered list (§5.4).

07. **Check every link and image.** For each link: confirm the visible text is descriptive, not
    "here" or a bare URL (§10.1); confirm internal links use an explicit, shallow path (§10.2);
    move any long or repeated URL to a reference-style definition placed per §10.3. For each
    image: confirm alt text is present and meaningful, or the image is confirmed decorative (§11).

08. **Audit every blank line.** For each blank line in the file, identify the reason from §3.1.
    If no reason from §3.1 applies, remove the blank line. Strip any trailing whitespace found
    (§3.5).

09. **Normalize line wrapping.** Re-wrap every prose paragraph and loose-list item to the file's
    chosen column width (§3.6). Confirm no inline span's delimiters straddle a physical line break.

10. **Check every code fence.** Confirm a language tag from §9 is present on every opening fence.
    Confirm no 4-space indented blocks remain anywhere in the file.

11. **Scan for avoidable HTML.** For each raw HTML tag found, confirm markdown genuinely cannot
    express the same structure (§12) before leaving it in place.

12. **Write §V — Changelog.** Add the `## §V — Changelog` section as the final section (§13).
    Use a pipe table with Version, Date, and Changes columns. Add the initial version row.
    Before finishing, re-confirm the Critical-Gate contract at the top of this document: the
    heading is exactly `## §V — Changelog` and nothing follows it.

13. **Run §C checklist.** Walk every check-ID against the file. Every check must pass before the
    file is committed.

14. **Scan §P prohibited patterns.** Confirm each pattern in §P is absent. If any is found, apply
    the fix from the corresponding §R row.

______________________________________________________________________

## §E — Examples

Each subsection presents a before-and-after pair for one commonly violated rule, with an explanation
of the check it addresses.

### E.1 — Paragraph grouping: correct vs. incorrect

**Incorrect — one idea fragmented into orphan lines:**

```markdown
Authentication tokens are rotated every 24 hours.

Requests made with an expired token return HTTP 401.

Always refresh the token before the expiration window closes.
```

**Correct — related sentences stay together; the blank line marks the idea boundary:**

```markdown
Authentication tokens are rotated every 24 hours.
Requests made with an expired token return HTTP 401.
Always refresh the token before the expiration window closes.

Rate limiting applies per API key, not per user account.
The default limit is 1 000 requests per minute.
```

**Violation:** the incorrect version creates three separate block elements from one coherent idea,
inflating the number of navigational anchors and preventing the reader from grouping the sentences
correctly by visual scan alone. Fails C-SP03 if blank lines accumulate beyond one.

### E.2 — Lead-in sentence spacing: correct vs. incorrect

**Incorrect — blank line severs lead-in from its list:**

```markdown
The config file supports three environment overrides:

- `API_URL` — base URL for all API calls
- `LOG_LEVEL` — one of `debug`, `info`, `warn`, `error`
- `TIMEOUT_MS` — request timeout in milliseconds
```

**Correct — lead-in and list are one block:**

```markdown
The config file supports three environment overrides:
- `API_URL` — base URL for all API calls
- `LOG_LEVEL` — one of `debug`, `info`, `warn`, `error`
- `TIMEOUT_MS` — request timeout in milliseconds
```

**Violation:** the blank line in the incorrect version severs the semantic unit, producing two
navigational anchors (the sentence and the list) where one was intended. Fails C-SP02.

### E.3 — List markers: correct vs. incorrect

**Incorrect:**

```markdown
* First item
* Second item
+ Third item
```

**Correct:**

```markdown
- First item
- Second item
- Third item
```

**Violation:** `*` and `+` markers are prohibited per §5.1. Fails C-L01.

### E.4 — Code fence without language tag: correct vs. incorrect

**Incorrect (raw markdown source):**

````markdown
```
Some command output here
```
````

**Correct:**

```text
Some command output here
```

**Violation:** the opening fence in the incorrect version has no language tag. Fails C-CF01. Fix:
add the appropriate tag from §9 — here `text` — immediately after the opening ```` ``` ````.

### E.5 — Link text: correct vs. incorrect

**Incorrect — non-descriptive text, then a bare URL:**

```markdown
See the setup guide [here](setup.md) for more info.

Check the latest run: https://ci.example.com/runs/4821
```

**Correct — descriptive phrase, and the URL wrapped as a link:**

```markdown
See the [setup guide](setup.md) for more info.

Check the [latest CI run](https://ci.example.com/runs/4821).
```

**Violation:** "here" tells a scanning reader nothing about the destination, and the bare URL is
ambiguous between literal text and an active link. Fails C-LK01 and C-LK02.

### E.6 — Image alt text: correct vs. incorrect

**Incorrect — no alt text on an informative image:**

```markdown
![](dashboard-error-state.png)
```

**Correct — alt text describes what the image shows:**

```markdown
![Dashboard showing a red error banner above the empty results table](dashboard-error-state.png)
```

**Violation:** empty alt text on an image that conveys information leaves a screen-reader user, or
anyone reading raw source, with nothing. Fails C-IMG01.

### E.7 — Line wrapping: correct vs. incorrect

**Incorrect — first item wrapped, second item run as one long line, no shared convention:**

```markdown
- **`src/app/**` → `dist/app/**`** (fully gitignored): every source file under this tree is
  compiled to its output counterpart once, at build time. No source file survives uncompiled.
- **No bare build-covered literal path string may appear in generated content.** Source files under `src/app/**` must not hardcode a literal path — author the alias reference instead.
```

**Correct — both items wrapped at the same target column:**

```markdown
- **`src/app/**` → `dist/app/**`** (fully gitignored): every source file under this tree is
  compiled to its output counterpart once, at build time. No source file survives uncompiled.
- **No bare build-covered literal path string may appear in generated content.** Source files
  under `src/app/**` must not hardcode a literal path — author the alias reference instead.
```

**Violation:** the incorrect version gives the two items different diff granularity and different
grep behavior for no semantic reason. Fails C-SP05.

### E.8 — Span integrity across a line break: correct vs. incorrect

**Incorrect — bold span opens on line 1, closes on line 2:**

```markdown
- **`src/app/**` → `dist/app/**`** (fully gitignored — see `.gitignore`):** every
  source file is compiled to its output counterpart once, at build time.
```

**Correct — the line break falls before the bold span starts:**

```markdown
- `src/app/**` → `dist/app/**` (fully gitignored — see `.gitignore`):
  **every source file is compiled to its output counterpart once, at build time.**
```

**Violation:** a reader or agent asked to quote the bold header verbatim cannot do so from a single
line in the incorrect version. Fails C-EM03.

### E.9 — Joining multiple terms: correct vs. incorrect

**Incorrect — bare slash, ambiguous relationship, path-shaped risk:**

```markdown
This standard's three position classes are Critical-Gate/Structural/Reference-Detail.
Run the check and confirm a pass/fail result before merging.
```

**Correct — relationship stated explicitly:**

```markdown
This standard's three position classes are Critical-Gate, Structural, and Reference-Detail.
Run the check and confirm a pass-or-fail result before merging.
```

**Violation:** the incorrect version reads as a file path fragment to a scanning human, and never
states whether the three classes are joint or exclusive. Fails C-TJ01.

### E.10 — Quotation marks vs. code spans: correct vs. incorrect

**Incorrect — duplicate marking and a scare-quoted ordinary word:**

```markdown
Set the mode to `"release"` and the build is 'done'.
```

**Correct — one marker per value, chosen by what the value actually is:**

```markdown
Set the mode to `release` and the build is complete.
```

**Violation:** `` `"release"` `` stacks a code span and straight quotes on the same literal value,
and `'done'` scare-quotes an ordinary word that needs no marking at all. Fails C-QT01 and C-QT03.

______________________________________________________________________

## §Z — Closing Gate Digest

> [!CAUTION]
> **CRITICAL-GATE — Avoid irreversible content deletion at deploy time.** Before finishing any
> edit that touches a changelog section, confirm the heading is exactly `## §V — Changelog` (H2,
> em dash) and that it is the last section in the file (§13) — a wrong heading string leaks the
> changelog into the deployed artifact, and a non-final position silently deletes every section that
> follows it. This is the one rule in this standard whose violation destroys real content rather
> than just degrading style: the workspace's deploy filter strips everything from the
> `## §V — Changelog` heading to end-of-file to remove source-only changelogs before they reach
> runtime artifacts, and neither symptom — wrong heading, wrong position — is visible to an
> author proofreading by eye, nor does any automated hook catch either before deploy.
> Satisfied-state signal: `grep -n '^## §V'` returns exactly one match, that match is
> `## §V — Changelog` verbatim, and no non-blank line follows it anywhere in the file.

______________________________________________________________________

## §V — Changelog

Each row records a released version, the date it was published, and the changes it introduced.

| Version | Date       | Changes                                                                                                                                                                                                                                       |
| ------- | ---------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 0.0     | 2026-09-14 | Initial LAIATH version: path aliases resolved to LAIATH's real layout (docs/lang, docs/standards), the 3 dangling `placeholder-notation.md` citations removed (rule kept), and the changelog-archive scheme created under docs/lang/. |
