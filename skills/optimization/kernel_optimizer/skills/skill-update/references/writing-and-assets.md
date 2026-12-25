# Writing the text and curating assets

## Text

- **Match the target file**: heading depth, table style, tone, comment density. Read the file
  (and its siblings) before editing; extend existing sections instead of adding parallel ones.
- **Lead with the claim**, then evidence and conditions: "X beats Y by <factor> when <condition>
  (<source>); loses when <condition>." Avoid narrative of the session.
- **Numbers**: value + unit + condition (see evidence-rules.md). Use the work dir's README or
  node JSON as the source, not a number recalled from chat.
- **Traps**: symptom → cause → fix, in one bullet each; name the exact flag/API.
- **Attempt logs**: tables (idea | base | result | note), adopted vs rejected, chronological
  for adopted steps; split by implementation variant when there are several.
- **Size discipline**: a sub-skill `SKILL.md` should stay an index (~100 lines); move detail to
  `references/`. A family `SKILL.md` gets ≤ a short paragraph per sub-skill.
- Dates as absolute dates (`2026-10-20`), never "today/yesterday".

## Assets (good code only)

- Put the **final, best** version(s) in `assets/`, not the history: v1..vN stay in the work dir;
  record in the attempt log what the history tried.
- Must build **from the asset directory** with a provided `build.sh` (no absolute paths except
  overridable defaults like `VAR=${VAR:-default}`), a `run.sh`, and a `reproduce.sh` that
  rebuilds every shipped configuration with its exact flags. Run it before committing and
  state the reproduced numbers in the report.
- Keep knobs as macros with defaults equal to the shipped behaviour; document final flags per
  configuration in the sub-skill (`references/<backend>.md`) and in `reproduce.sh`.
- Probes and analysis scripts that produced the evidence go to `assets/probes/` and
  `assets/tools/` with a usage docstring.
- Third-party tables/code: note the origin and license in the asset table. No binaries, no
  large data, no build outputs in `assets/`.
- Bad attempts: no code — one row in the attempt log, macro name if it still exists in the
  shipped source as an off-by-default knob.
- Workflow-run code (`memory/nodes/<id>.cpp`): extract only the accepted best node, make it
  standalone (ULT slot interface documented) or keep it as a referenced snippet; check it
  still compiles outside the run directory.
