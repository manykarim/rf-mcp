# Tasks

## 1. Measurement first: harness support and the baseline

- [x] 1.1 Add `agy-<model>` models to the eval harness (D9): command line, `.agents/mcp_config.json` written in `prepare`, `mcp+sync` syncing for `agy`, and an agy stream-json loader in `graders.load_transcript` (calls, texts, turns, tokens). Verify with `test_graders.py` cases on a trimmed agy recording in `tests/e2e/agent_eval/recorded/` and a `--dry-run` that prints the agy command.
- [x] 1.2 Add the `mcp@<label>` condition with `--rf-mcp <label>=<dir>` (served from `<dir>/src` in the project env, else `uv run --directory <dir> rf-mcp`; labeled `mcp-<label>`), and `mcp+sync@<label>` for Codex and agy. Verify with a unit test of `parse_conditions` and a `--dry-run` showing both servers.
- [x] 1.3 Add `--guard`, which installs the pip/uv guard shims for every condition, and the `ux_tricentis` scenario in the baseline suite (graded by the generic authoring branch). Verify with a unit test that the shims are on the agent PATH for `mcp`, and with a dry run seeding `ux_tricentis`.
- [x] 1.4 Document the agy models, `mcp@<label>`, `--guard` and `ux_tricentis` in `tests/e2e/agent_eval/README.md`. Verify that the README examples run with `--dry-run`.
- [x] 1.5 Freeze the spike as `tests/e2e/agent_eval/spike_snapshots.py` (D10 E0), with JSON output: output characters per statement class, snapshot characters, controls kept, the three avoidable failures, and the seconds for the styled-radio alternatives. Run it against `main` and save the result as the E0 baseline, `out/e0-main.json`. Verify that the file exists and that its numbers match the design's spike table within ±10%.
  - Result (2026-12-14, main 7a8b759, kept in the session scratchpad `e0/e0-main.json`, since `out/` is not git-ignored): snapshot characters match exactly (Tricentis 3,336 / 1,497 / 76, 40/40 controls), as do the radio results (fail 3.2 s ×2, pass 1.1 s ×3) and the `#make` error. Timings were slower on a loaded machine: session start 4.2 s (spike 3.5 s), first `New Browser` 4.5 s cold. E0 therefore compares against this same-day run, not against the design table.
- [x] 1.6 Create a `main` worktree for `mcp@main`, then run the E1 baseline half: `ux_tricentis,s6_web_author,fx_browser` × `haiku,cx-gpt-6-luna,agy-gemini-4-hydrogen-low` × `mcp@main`/`mcp+sync@main` × 2 repetitions, `--guard --parallel 2`. Verify that 18 graded runs have metrics and that no run reports `env_changed`.

## 2. Aliases and checks before sending

- [x] 2.1 Add the aliases `rf_repl` `code`/`input` → `statement`, `rf_debug` `statement`/`code` → `command` and `rf_doc` `patterns` → `pattern` to `ARGUMENT_ALIASES` (D6). Verify with tests in `tests/test_server_fixes.py`: an alias works when the published name is absent, the published name wins when both are given, and the published schema is unchanged.
- [x] 2.2 Implement the dot-command check (D5) for REPL sends: the known list, unique prefixes, a mapping of common mistakes, and refusal without a session command. Verify with unit tests (`.lib Browser` refused with the `.doc Browser` suggestion, `.kw click` and `.vars --user` sent) and an integration test that compares the list with `robotcode repl` `.help` output.
- [x] 2.3 Implement the `#` argument check (D5) for REPL and debug sends. Verify with unit tests: `Get Element Count    #make` refused with a `css=#make` suggestion; comment lines, `css=#make`, `\#make` and `${x}#y` sent.

## 3. Concise session output

- [x] 3.1 Add `output: concise|full` (default `concise`) to `rf_repl` and `rf_debug` for `send`, `wait` and `result`, threaded to the runner (server mode only). Verify that `test_server_tools.py` checks the schema and the tool reference (`docs/MCP_TOOLS.md` regenerated and its test passing).
- [x] 3.2 Implement `concise_output` (D1): drop the curated routine INFO patterns from passed parts, keep everything else, and never filter failed parts. Verify with unit tests on outputs recorded from the parity transcripts (click, fill, browser launch JSON dropped; `Log` message, `${x} = `, `[ WARN ]` and the snapshot kept; a failed part unchanged).
- [x] 3.3 Implement echo de-duplication (D2). Verify with unit tests: a snapshot echo is dropped, `=> 1` is kept, and an echo that no log line repeats is kept.
- [x] 3.4 Apply concise output per part before the caps in single and batched sends. Verify with a session round-trip test (real robotcode REPL with BuiltIn) showing that `Log` output survives in concise mode and that `output="full"` matches the robotcode text.

## 4. Snapshot reduction and find

- [x] 4.1 Parse the `Aria Snapshot:` block and reduce it above 1,500 characters to interactive, landmark and heading lines, with the hidden-lines note (D3). Verify with unit tests on the recorded Tricentis `css=body` snapshot (all 40 controls kept, at most 1,900 characters, note present) and the SauceDemo login snapshot (unchanged).
- [x] 4.2 Store the last full snapshot per session (LRU of 64) and add `rf_repl action="find"`: substring or regex match, ±2 lines of context, `...` gaps, the output cap, and an error when the session has no snapshot. Verify with unit tests, and with a server test that `find` makes no robotcode call.
- [x] 4.3 Mention `find` and `output="full"` in the `rf_repl` description and the hidden-lines note, within the tool-description rules ("Use when" first). Verify that the description and schema tests pass.

## 5. Import on a missing keyword

- [x] 5.1 Build the keyword index from libdoc (D4): candidates are the catalogue library names for the installed distributions plus the standard libraries, `robot.libdoc` JSON in the project environment, Robot name normalization, a cache per interpreter and distribution fingerprint, and a 60 s budget. Verify with unit tests using a fake libdoc runner (cache hit, budget fallback) and an integration test on the parity project environment (`New Browser` → Browser only; `Go To` → Browser and SeleniumLibrary).
- [x] 5.2 On a server-mode REPL failure "No keyword with name 'X' found" with exactly one provider that is not imported: send `Import Library    <lib>`, resend the part once, and add the note. Ambiguous keywords get an instruction naming the libraries. Verify with session tests: the `New Browser` resend passes with the note; `Go To` gets no import; a second failure is not retried.
- [x] 5.3 Check what `.save` writes after an import-on-miss. If it saves the import as a step, add the save instruction to move it to `*** Settings ***`. Verify with an integration test that saves a session that used import-on-miss and asserts on the saved file and the instruction.

## 6. Hints and guidance

- [x] 6.1 Add the built-in rules `browser-pointer-intercepted` and `browser-explore-timeout` (D7). The timeout rule applies to REPL and debug output only. Verify with `tests/test_hints.py` cases using the recorded messages (the ideal-radio interception; the 10000 ms click timeout in the REPL; no exploration hint on `rf_run` output).
- [x] 6.2 Replace the `css=body` guidance (D8) in `builtin_rules.py`, `rf-locators/SKILL.md`, `rf-locators/references/shadow-dom-iframes.md`, `rf-robotcode/references/repl-authoring.md` and the `rf_repl` description. Verify with a test that no built-in skill or hint recommends `css=body` except as the first look at a new page, and none recommends `css=main`; the instructions length test must still pass.

## 7. Experiments: confirm the improvement

- [x] 7.1 Run E0 (`spike_snapshots.py`) on the branch and compare it with `out/e0-main.json`. Verify that a report table records output-character reduction per statement class (target −30% or better on the recorded click/fill/launch sequence), controls kept at 100%, the three avoidable failures prevented, and import-on-miss timing.
- [x] 7.2 Run the E1 branch half with the same settings as 1.6 (conditions `mcp`/`mcp+sync`), interleaved by repetition. Verify that 18 graded runs have metrics and no `env_changed`.
- [x] 7.3 Analyse E1 against the design's acceptance targets: REPL/debug output characters, inspection characters, "No keyword" failures for single-provider keywords, failed sends per run, pass rate, median turns and wall time. Verify that a results table is in the harness README under a dated heading. Any target that was missed is stated as missed, with its cause from the transcripts.
- [x] 7.4 If a target is missed, record the follow-up in the change (design Open Questions or a new task) rather than tuning thresholds to fit. Verify that the decision is written down.

## 8. Docs and release

- [x] 8.1 Update `docs/RELEASE_NOTES_v2.0.0.md` (concise output and `output="full"`, `find`, import-on-miss, checks before sending) and regenerate `docs/MCP_TOOLS.md`. Verify that the docs and tool-reference tests pass.
- [x] 8.2 Run the full checks. Verify that `uv run ruff check .`, `uv run mypy src` and `uv run pytest -q` pass, with only the known pre-existing local failures.
