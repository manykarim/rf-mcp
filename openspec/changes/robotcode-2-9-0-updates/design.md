# Design

## Context

- The minimum robotcode lives in one constant, `MIN_ROBOTCODE` in `runner/environment.py`. The project-robotcode check (`Version(found) >= Version(MIN_ROBOTCODE)`), `rf-mcp doctor`, `INSTALL_HINT`, the client-mode instruction and the too-old hint (`builtin_rules.py` rule 27) all read it. `pyproject.toml` states the floor again; `test_project_config.py` and `test_docs_versions.py` already fail when the package requirement or a docs floor differs from the constant.
- `own_robotcode_requirements` pins `robotcode[all]==<own version>` plus each installed `robotcode-*` sub-package exactly, because older uv versions would not accept a transitive pre-release pin when layering.
- The upstream skill checkout used in exploration (`robotframework-agent-plugins` `next`) is shallow at a6198b2. rf-mcp's `practices.md` maps P1-P46 from the state around 2026-11-09 and names no commit.
- A test run of the whole suite (without e2e) with robotcode 2.9.0 layered over the dev230 lock passed (649 passed, 36 skipped).

## Goals / Non-Goals

**Goals:**
- One edit of `MIN_ROBOTCODE` plus `pyproject.toml` moves every floor; tests keep them equal.
- The checklist records which upstream release it matches, so the next release is a diff, not a re-read.

**Non-Goals:**
- `rf_results action="compare"`, `diff --exit-code` as a tool option and `--group-by-metadata`: they add tool surface and get their own change.
- Using `ROBOTCODE_SESSIONS_DIR` or the `deprecated` flag of `doc --format json`. Neither changes what rf-mcp returns today.
- Re-numbering the existing practices P1-P46.

## Decisions

**D1 - Floor is the release `2.9.0`, compared with `packaging`.** `Version("2.9.0.dev230") < Version("2.9.0")`, so a project with a 2.9.0 pre-release falls below the minimum and gets rf-mcp's robotcode layered onto its interpreter, the same path older versions already take. Alternative: keep `>=2.9.0.dev230` and only update the lock. Rejected by the user; it would keep the pre-release install advice alive.

**D2 - Keep the exact sub-package pins in `own_robotcode_requirements`.** With a release they are no longer needed for uv, but they still make the layer match rf-mcp's own robotcode exactly and cost nothing. Only the docstring changes to say why they stay. Alternative: pin only `robotcode[all]`. Rejected because a sub-package release ahead of the meta-package would make the layer differ from what rf-mcp tested.

**D3 - Append new practices as P47 and above; change existing rows in place.** `test_builtin_skills.py` keys its key-rule checks on the P numbers, so renumbering would break those references. New rows:

| # | Upstream source | rf-mcp mapping |
|---|---|---|
| P47 | `results compare` for several runs | not available in rf-mcp: `rf_results action="diff"` per pair (separate change) |
| P48 | `diff --exit-code` bitmask as a CI gate | not applicable: a CI gate runs robotcode directly; `rf_results diff` returns the categories |
| P49 | isolated runners (`uvx`, `pipx run`) lack project libraries | config-profiles.md (Environment): rf-mcp layers onto the project interpreter |
| P50 | project rules defined elsewhere come before the skill's style | repl-authoring.md (Authoring loop) |
| P51 | import resources as the project's files do; by name with `python-path` | repl-authoring.md (Input rules) |
| P52 | messages cut to whole lines within `--message-chars` (default 120, 0 = all) | results.md; `message_chars` on summary, show, diff |
| P53 | `.set --test/--suite/--global`, typed values | debugging.md (At the stop) |

Changed row: P29 (a debug run started again is a new session; the next run's breakpoints go to `start`). The upstream diff from 3a16265, the state the checklist was made from, to a6198b2 confirmed this list (task 3.1).

**D4 - The selection warning matches suite file extensions, not just `.robot`.** It accepts `.robot` and `.robot.md` (lower-cased). `__init__.robot.md` counts as a suite file in robotcode 2.9.0, so the warning text about parent `__init__` setups stays correct.

**D5 - `message_chars` is passed for `summary`, `show` and `diff`.** `results summary --message-chars` exists since dev230 and in 2.9.0; the condition in `cli_runner` widens and the parameter description names all three.

## Risks / Trade-offs

- [A user's project pins a 2.9.0 pre-release and has no uv] → it falls back to rf-mcp's own robotcode without project libraries. The existing fallback warning and `rf-mcp doctor` say to update the project's robotcode; the release notes say so too.
- [Upstream adds practices after a6198b2] → the checklist names its commit; the next sync diffs from there.
- [A `.robot.md` path that is not a suite (plain Markdown named that way)] → the warning only advises and the run still happens.

## Migration Plan

1. Raise the floor in `pyproject.toml` and `MIN_ROBOTCODE`, then `uv lock --upgrade-package robotcode` (and its sub-packages) and `uv sync`.
2. Run the full suite, including the e2e REPL tests, against the locked 2.9.0.
3. Rollback: revert the commit; the dev230 lock comes back with it.
