# Proposal

## Why

A 2026-12-14 parity experiment compared rf-mcp 2.0 with 0.36 on web tasks: 55 graded runs with Claude Haiku, gpt-6-luna and Gemini 4 Hydrogen. 2.0 passed more often (17/26 vs 10/29) and needed fewer tool calls, but small agents spent much more context and time on page exploration in it:

- **REPL output is noisy.** 35% of all `rf_repl`/`rf_debug` output was routine library INFO logging ("Clicks the element", browser launch JSON), and 9% was the `=>` echo.
- **Page snapshots are big.** Inspection averaged 14k characters per run against 3.4k in 0.36, because 67 of 116 `Get Aria Snapshot` calls used `css=body`. rf-mcp's own hints, its `rf-locators` skill and its REPL authoring reference teach exactly that.
- **REPL sends fail for avoidable reasons:**
  - a library that was not imported (9 sends: "No keyword with name 'New Browser' found");
  - `#id` read as a comment, so the keyword received 0 arguments;
  - unknown dot-commands (`.lib`);
  - wrong parameter names (`code`, `input`, `patterns`);
  - 23 Browser timeouts of 10 seconds on custom-styled radio buttons and checkboxes, which fail with "intercepts pointer events".

A follow-up spike measured where the fixes have to go:
- robotcode's REPL has no library preload or log-level option.
- `depth=` did not change snapshot size on the tested pages.
- Scoping a snapshot to the form works, but `css=main` was a trap on Tricentis: it holds only the page header.
- An interactive-only filter halved the Tricentis snapshot (3,336 → 1,802 characters) and kept all 40 controls.
- On the hidden radio buttons, clicking the label, the exact text, or using `force=True` passes in about 1 s, while `role=radio` still times out.

## What Changes

- **Concise session output.** `rf_repl` and `rf_debug` sends drop routine library INFO lines from passed parts, using a curated list of patterns. They keep warnings, failures, variable assignments, `Log` output and snapshots. The `=>` echo of a value that a log line already showed is dropped too. A new `output` parameter (`concise` by default, `full` on request) returns the raw output.
- **Reduced snapshots.** In concise output, a `Get Aria Snapshot` result longer than a threshold is shortened to its interactive and landmark lines plus headings, with a note on how many lines were hidden. The full snapshot of the last send is kept per session, and a new `rf_repl action="find"` returns only the snapshot lines that match a text or regular expression, with some context. This mirrors Playwright MCP's `browser_find`.
- **Import on a missing keyword.** When a REPL send fails with "No keyword with name 'X' found", and exactly one installed library that the session has not imported provides `X`, rf-mcp imports that library and sends the statement again once. The response says what it imported. When the keyword is ambiguous (`Go To` is in both Browser and SeleniumLibrary), nothing is imported and the response names the candidates.
- **Checks before sending.** A send is refused without running when:
  - it contains an unknown dot-command; the response lists the valid ones and maps common mistakes (`.lib` → `.doc <lib>`, `.keywords` → `.kw`);
  - an argument token starts with `#`, which Robot Framework reads as a comment; the response suggests `css=#id` or `\#`.
- **Parameter aliases.** `rf_repl` accepts `code` and `input` for `statement`. `rf_debug` accepts `statement` and `code` for `command`. `rf_doc` accepts `patterns` for `pattern`.
- **New hints:**
  - an action that fails with "intercepts pointer events" suggests clicking the label or the exact text, or `force=True`;
  - a Browser timeout during a REPL session suggests `Set Browser Timeout    3s` while exploring.
- **Snapshot guidance.** The built-in hints, the `rf-locators` skill, the REPL authoring reference and the `rf_repl` description stop teaching `css=body`. They teach scoping to the form, dialog or section being worked on, `css=body` only to get oriented on a new page, and `find` for one element.
- **Eval harness:**
  - agy models (`agy-<model>`), driven through `.agents/mcp_config.json` and stream-json;
  - an `mcp@<dir>` condition that serves rf-mcp from another checkout, for before/after comparisons;
  - a `--guard` flag that installs the pip/uv guard shims for every condition;
  - a new exploratory scenario, `ux_tricentis`.
- **Experiments.** A deterministic spike measures output and snapshot sizes before and after on three pages. An agent comparison runs `main` against this change with the same models and tasks. Acceptance targets are in `design.md`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `robotcode-mcp-tools`: `rf_repl` gains import-on-miss and checks before sending, an `output` parameter for sends, and a `find` action.
- `agent-context-budget`: concise session output (INFO filtering, echo de-duplication), reduced snapshots, and parameter aliases for `rf_repl`, `rf_debug` and `rf_doc`.
- `robotcode-error-hinting`: built-in rules for intercepted pointer events and for Browser timeouts while exploring.
- `mcp-skills-provider`: the built-in skills and hints teach scoped snapshots and `find` instead of `css=body`.
- `coding-agent-eval-harness`: agy models, the `mcp@<dir>` condition, guards for every condition, and the `ux_tricentis` scenario.

## Impact

- **Code:**
  - `src/robotmcp/runner/session_runner.py`: send pipeline, output filter, snapshot store, import-on-miss, checks before sending;
  - `src/robotmcp/server.py`: `rf_repl`/`rf_debug` parameters and description, the `find` action;
  - `src/robotmcp/args.py`: aliases;
  - `src/robotmcp/hints/builtin_rules.py`;
  - built-in skills under `src/robotmcp/skills/builtin/`;
  - `tests/e2e/agent_eval/` (runner, env, graders, scenarios, README).
- **API:** new optional parameter `output` on `rf_repl`/`rf_debug` sends, and the new action `rf_repl action="find"`. Both are additive. The default output becomes concise, which changes what agents see; `output="full"` restores the old output.
- **Dependencies:** none new. Import-on-miss uses Robot Framework's libdoc in the project environment, cached per environment.
- **Client mode:** unchanged apart from the hints and the checks before sending, which apply to the statement before the command is built. Output filtering and import-on-miss need server-side execution.
- **Docs:** `docs/MCP_TOOLS.md` (regenerated), and the `RELEASE_NOTES_v2.0.0.md` tool table.
