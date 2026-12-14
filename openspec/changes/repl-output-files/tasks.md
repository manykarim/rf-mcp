# Tasks

## 1. Measurement first

- [x] 1.1 Extend `tests/e2e/agent_eval/spike_snapshots.py` (D8 E0) with `Get Page Source` on SauceDemo and Tricentis, `${rows}=    Evaluate JavaScript` returning all Tricentis form fields, and a whole-page Tricentis snapshot. Record per statement: inline characters, the files written with their sizes and longest line, and the seconds of any extra session call. Run it on the current tree (the `repl-web-exploration` state) and on the `main` worktree, and save `e0/e0-branch2.json` and `e0/e0-main2.json` in the scratchpad. Verify that both files exist and that the page-source statements show the 200-character cut echo on both sides.
- [x] 1.2 Add the saved-file read metric to the graders (spec "Graders count output read back from saved files"): per run, the number of read, search and shell calls whose arguments name a path containing `rf-mcp/` inside the output folder, the characters of their results, and how many of them read a whole file (a read tool without offset or limit, or `cat`/`type`/`Get-Content` without a filter), for Claude Code, Codex and agy transcripts. Verify with `test_graders.py` cases: a grep on a saved snapshot counts 1 read and its result characters, a `Read` of `tests/web/insurance.robot` counts nothing, and a whole-file `Read` of a saved file counts as whole.

## 2. Retire the `output` parameter

- [x] 2.1 Add `RETIRED_ARGUMENTS = {"rf_repl": {"output"}, "rf_debug": {"output"}}`, dropped by the `ArgumentAliases` middleware before validation (D1). Remove `output` from `rf_repl`, `rf_debug`, `run_repl`, `run_debug` and `_send_part`, and make concise output unconditional for `send`, `wait` and `result`. Verify with tests in `tests/test_server_fixes.py` (`output="full"` and `output="concise"` run like a call without it) and `tests/test_server_tools.py` (no `output` property in either input schema). Adjust the existing `output="full"` round-trip test in `tests/test_concise_output.py`.
- [x] 2.2 Replace "output='full' is unfiltered" in the `rf_repl` description with the saved-output sentence (D7), and remove `output="full"` from the reduced-snapshot note in `concise.py`. Regenerate `docs/MCP_TOOLS.md`. Verify with the description-needle tests in `tests/test_server_fixes.py` (the text mentions saved files, does not mention `output='full'`, and stays at or under 600 characters) and the tool-reference test.

## 3. Output file store

- [x] 3.1 Add `ServerConfig.output_files` (`auto|on|off`, `--output-files`, `RF_MCP_OUTPUT_FILES`) and a resolver: `auto` is on for stdio only, off for http/sse on any address; client mode never writes (D5). Verify with config unit tests covering stdio, `127.0.0.1`, `localhost`, `0.0.0.0`, and the `on`/`off` overrides.
- [x] 3.2 Implement the session file store (D5, D6):
  - the folder `<output folder>/rf-mcp/<session id>/`, with `rf-mcp/.gitignore` holding `*`;
  - numbered `NNN-<kind>.<ext>` names, with the extension sniffed from content;
  - at most 50 files per session;
  - the folder removed on `stop`;
  - folders of sessions robotcode no longer lists removed on `start` and `stop` and at server start (older than 24 hours when robotcode cannot list them);
  - `OSError` reported to the caller rather than raised.

  Verify with unit tests in a temp project: the names and extensions, the 51st file evicting the 1st, stop removing the folder, an unlisted folder swept and a listed one kept, an old folder swept and a fresh one kept when the list is unknown, `git check-ignore` passing on a saved file, and a read-only folder giving an error result. A real-session test: a folder left by an earlier server run is removed at server start, and a session ended outside rf-mcp loses its folder at the next stop.

## 4. Save large log entries

- [x] 4.1 Give `concise_output` a `saver` callback (D2). Entries over 1,500 characters, in passed and failed parts, are saved and replaced by their stand-in: the reduced snapshot plus a note naming the path, or the first lines up to 300 characters plus the size and path. Saving happens before the output cap. Verify with unit tests on the snapshot fixtures (the reduced lines unchanged, the note names the file and not `output="full"`), a 48k `Log Source`-style HTML entry (stand-in under 600 characters, file holds the whole text), a 200k entry (response under the cap and stand-in intact), and a short entry (inline and no file).
- [x] 4.2 Wire the store into `_execute_session_cmd` for `rf_repl` and `rf_debug` `send`/`wait`/`result` when output files are on. Add `SessionResult.output_files` (absolute paths in output order, omitted when empty) and put the search hint once in `instruction`, with `Select-String` added when the server runs on Windows. Keep the reduced snapshot plus `find` when files are off, and add a warning on write errors. Verify with a real session round trip (BuiltIn `Log` of a 5,000-character text) checking `output_files`, the hint and the file content, the same send with files off (no file, no `output_files` field), and a call through the MCP server listing `output_files`. There is no output-schema test: the tools return a plain dict.

## 5. Save returned values cut by the REPL

- [x] 5.1 Detect cut echoes in a passed `rf_repl` part (D3): a `=> <repr>` or `${name} = <repr>` line of at least 190 characters containing reprlib's `...`. Collect the last `=>` value and the cut assigned variables. Verify with unit tests on the echo shapes from the spike (a 500-character string, a 40-item list, a dict over 50 keys, and a short value containing `...` that does not count).
- [x] 5.2 Implement the helper part (D3): one `Evaluate` line writing each target with forward-slash paths (string as text; dict, list or tuple as indented JSON with a `str` fallback) and returning `$_`. It is sent after the part, its output is dropped, a failure becomes a warning with the cut echo kept, and the stand-ins replace the echoes. An unassigned value that is not the last gets the "assign it to a variable" note. Verify with real-REPL tests (BuiltIn only):
  - `Evaluate    "x" * 5000` saves 5,000 characters;
  - `${d}=    Evaluate    [...]` saves JSON, and `${d}` and `${_}` are unchanged afterwards;
  - a cut value followed by `Log    x` gets the note;
  - a helper that fails because the folder is read-only leaves `${_}` unchanged and adds a warning.
- [x] 5.3 Post-process HTML and XML files with a line over 1,000 characters (a line break before each tag, D5). Verify with a unit test on a one-line 40,000-character HTML page: a search for one `id` returns a single short line.
- [x] 5.4 Browser integration (skipped unless `RF_MCP_WEB_PYTHON` is set): `Get Page Source` on a local page served by the widget lab yields a `.html` file with the whole source, and `Evaluate JavaScript` returning 300 objects yields a `.json` file. Verify by running it with the parity project environment.

## 6. Keep helpers out of saved tests

- [x] 6.1 After `rf_repl action="save"`, and after a send part that is a `.save` command, remove from the written file every line that contains the session's `/rf-mcp/<session id>/` folder, rewriting the file only when something was removed (D4). Verify with a real-REPL test: a session that saved a value, then `save`, writes a file with the agent's statements and no helper. Repeat with `.save -a` sent in a send and with a session that saved nothing (file byte-identical to robotcode's).

## 7. Guidance and docs

- [x] 7.1 Update the `rf-locators` Browser row and add a "Large output" section to `rf-robotcode/references/repl-authoring.md` (D7): the file named in the response, grep and `Select-String` examples, and assigning a value to have it saved. Remove every mention of `output=`. Verify with a test that reads `skill://rf-locators/SKILL.md` and checks for the search command and the absence of `output=`.
- [x] 7.2 Update `docs/RELEASE_NOTES_v2.0.0.md` (the session-output bullets: `output` removed and ignored, saved output files, `--output-files`) and the configuration docs that list server options. Verify with a search that `output="full"` appears in no doc or skill outside `openspec/` and the eval README history.

## 8. Experiments and results

- [x] 8.1 Run E0 with this change (`e0/e0-files.json`) and compare it with `e0-main2.json` and `e0-branch2.json`: inline characters per statement class, files written, the longest file line, and the helper call time. Record the table in the design's Open Questions and, if the helper costs over 1 s per call, say so there. Verify that the comparison file exists and that every page-source statement has a file holding the whole source.
- [x] 8.2 Run E1 on this change: `ux_tricentis,s6_web_author,fx_browser` × `haiku,cx-gpt-6-luna,agy-gemini-4-hydrogen-low` × `mcp`/`mcp+sync` × 2, with `--guard --parallel 2`. Verify that 18 graded runs have metrics, including the saved-file read metric, and that none reports `env_changed`.
- [x] 8.3 Compare E1 against the stored `main` and `repl-web-exploration` runs on the D8 metrics, and write the results, targets met or missed, and causes into a new section of `tests/e2e/agent_eval/README.md`. Verify that every D8 target has a row with its value and a met/missed mark.

## 9. Full checks

- [x] 9.1 Run `ruff check`, `mypy src` and the full `pytest`. Run `openspec validate repl-output-files --strict`. Verify that all pass, or that every failure is explained and fixed.

## Workflow follow-up

- Archive `repl-web-exploration` before this change. This change modifies its "Large snapshots are reduced in concise output" requirement and removes its "Session sends choose concise or full output" requirement, so archiving this change first is refused.
