# budget-exempt.d

Drop-in files for `plan-explore-budget.py`. Each `*.json` file here is `{"bash_regex": ["<regex>", ...]}`.
A Bash call of the `plan` agent whose whole command (stripped) matches one of the regexes, with `re.fullmatch`,
is neither counted against the 45-call budget nor denied by it. Use it for a bookkeeping command that explores nothing.

- Anchor each pattern to a script path and named subcommands; allow no shell chaining beyond an optional `2>&1`
  and one `| head -N` or `| tail -N`.
- A prior-art command (`gh pr`, `git log --all` and the like) is never exempt, whatever a pattern says.
- An unreadable file, a wrong shape or a pattern that does not compile is ignored and recorded as a hook-error note.
- The built-in patterns (`EXEMPT_BASH_RE`, bookkeeping scripts of this repo) live in the hook file.
