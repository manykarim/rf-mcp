# Proposal

## Why

The 2026-12-12 review of rf-mcp 2.x confirmed five bugs. Each is small, and each breaks a documented workflow:

- **Batched client-mode sends do not parse in PowerShell.** A multi-part `rf_repl` or `rf_debug` send in client mode
  joins the full commands with `&&`. Each command starts with `$env:X="1";` assignments, and PowerShell 7.6.9 rejects
  an assignment after `&&` with `ParserError: Unexpected token '="1"'` (reproduced). The only test checks that `&&` is
  present, not that the command runs. Batching is what the tool descriptions and the batching nudge tell agents to
  do.
- **`.save` breaks on spaces and double quotes.** `rf_repl action='save'` appends `save_path` unquoted, so
  `tests/new suite.robot` becomes two arguments. It also escapes `"` in `test_name` as `\"`. robotcode splits
  dot-command arguments with `shlex` with escapes switched off, so a test named `Say "hi"` fails with
  `No closing quotation` (reproduced). This happens in both modes.
- **The merge pointer disappears when tests still fail.** `rf_results action='merge'` says
  `Merged into '<file>'. Inspect it with rf_results(output_path=...)` only on exit code 0. rebot's exit code is the
  number of failed tests, so after a rerun that leaves failures (the case that needs the merge), the agent gets no
  pointer, and gets runtime hints for a merge that worked (2 failures: exit 2, `merged.xml` written, no pointer).
- **Project hints are read per call only by `rf_diagnose`.** The other tools attach hints from the `hints.toml` found
  at start-up. `docs/CONFIGURATION.md` says "Custom hints are read again for each call's root". A project whose root
  differs from the startup root, through the `root` argument or MCP roots, never gets its own hints on `rf_run`,
  `rf_repl` or `rf_debug`. An edited `hints.toml` takes effect only after a restart.
- **Version drift in the docs.** `docs/RELEASE_NOTES_v2.0.0.md` still names robotcode `>= 2.9.0.dev115`, but the floor
  has been 2.9.0.dev230 since #170.

## What Changes

- In client mode, a batched PowerShell command sets the environment once and joins only the robotcode invocations
  with `&&`. bash keeps its per-command prefix, which already parses. Both stop at the first failing part. A test runs a two-part batch
  in real PowerShell 7 and bash.
- `.save` quotes its path and test name the way robotcode's dot-command parser reads them: double-quoted when they
  hold spaces or quotes, with `"` written as `"'"'"`. Paths with spaces and names with `'` or `"` round-trip, on
  Windows paths too.
- `rf_results action='merge'` treats exit codes 0 to 250 as a completed merge. It always returns the
  `Merged into '<file>'` instruction and attaches no hints, and it states the number of failed tests the merged
  result holds. Exit codes 251 and above stay errors with hints.
- Every server-mode tool attaches hints from the call's project: `--hints-file`, else
  `<call root>/.robotframework/hints.toml`. The rules are re-read when that file changes. Load errors in a per-root
  file are logged and reported in the response's `warning` once per file version.
- `docs/RELEASE_NOTES_v2.0.0.md` names the dev230 floor. A docs test checks that every robotcode version floor in the
  docs equals `MIN_ROBOTCODE`.

## Capabilities

### New Capabilities
None.

### Modified Capabilities
- `hybrid-execution-modes`: a new requirement that batched client-mode commands run in both supported shells.
- `robotcode-mcp-tools`:
  - a new requirement that `.save` arguments round-trip;
  - a new requirement that a merge with failed tests counts as completed.
- `robotcode-error-hinting`: hints come from the call's project root and are re-read when `hints.toml` changes.

## Impact

- **Code:**
  - `src/robotmcp/runner/session_runner.py`: `_send_batch` and `format_dot_save_command`.
  - `src/robotmcp/runner/shell_escape.py`: a function that formats a batch.
  - `src/robotmcp/runner/cli_runner.py`: a hint engine per root, the merge exit handling.
  - `src/robotmcp/server.py`: the merge instruction, using the shared per-root engine in `rf_diagnose`.
- **Tests:** `tests/test_shell_roundtrip.py`, `tests/test_session_fixes.py`, `tests/test_hints.py`,
  `tests/test_server_tools.py`, and a new docs consistency test.
- **Docs:** `docs/RELEASE_NOTES_v2.0.0.md`.
- **Not touched:** no new dependencies, no API or tool-schema changes. The server instructions still come from the
  startup root (documented).
- **Independent of `secure-remote-http`:** the two changes touch different requirements and can merge in either order.
