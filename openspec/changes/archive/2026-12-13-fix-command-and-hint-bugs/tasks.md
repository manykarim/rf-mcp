# Tasks

## 1. Batched client-mode commands

- [x] 1.1 Add `format_cli_batch(commands, shell)` to `shell_escape.py`:
  - PowerShell: environment prefix once, bare commands joined with ` && `;
  - bash: the full commands joined with ` && `.
- [x] 1.2 In `SessionRunner._send_batch`, build the client-mode `shell_command` with `format_cli_batch` from each
  part's argument list. Remove the outdated comment.
- [x] 1.3 Replace the `" && " in shell_command` assertion in `tests/test_session_fixes.py` with a check that the
  PowerShell batch holds the environment prefix exactly once.
- [x] 1.4 Extend `tests/test_shell_roundtrip.py`, run in `pwsh` and bash when installed:
  - a two-part batched send against a live session: both parts run, exit 0;
  - a batch whose first part fails: the second part does not run, exit non-zero.

## 2. `.save` quoting

- [x] 2.1 Add `quote_dot_arg(value)`: bare when the value has no whitespace or quotes, otherwise double-quoted with
  `"` written as `"'"'"`.
- [x] 2.2 Use it in `format_dot_save_command` for `save_path` and `test_name`.
- [x] 2.3 Unit-test the round-trip through robotcode's `_split_command_args` (skipped if the import fails), and
  through a local copy of its `shlex` settings. Cover `It's Saved`, `Say "hi"`, a mix of both quote kinds,
  `tests/new suite.robot` and `C:\My Tests\login.robot`.
- [x] 2.4 Extend the round-trip in `tests/test_shell_roundtrip.py` with `save_path` containing a space and
  `test_name` containing `"`. Check the file and the test name. Add a server-mode `rf_repl save` test with the same
  values.

## 3. Merge exit codes

- [x] 3.1 In `rf_results`, treat a merge with `0 <= exit_code <= 250` as completed:
  - set the `Merged into '<file>'` instruction;
  - add `It holds N failed test(s).` when N > 0;
  - drop the hints.
- [x] 3.2 Test with a real rebot run in `tests/test_server_tools.py`:
  - a pinned run with 2 failing tests, plus a rerun, merged gives exit 2, the instruction, and no hints;
  - merging a non-result file gives exit 252, hints, and no instruction.

## 4. Hint engines per root

- [x] 4.1 Add `CliRunner.hints_for(root)`:
  - the engine is cached under `(path, mtime_ns, size)` of the resolved hints file;
  - without a file, a shared engine with only the built-in rules;
  - load errors are kept per cache key.
- [x] 4.2 Use `hints_for(resolved_root)` in `CliRunner.execute`, in `SessionRunner`'s hint attachment and in
  `rf_diagnose`. Remove `_effective_hint_engine`.
- [x] 4.3 Add the load errors of a per-root file to the response `warning`, on the first call for each file version.
- [x] 4.4 Tests in `tests/test_hints.py`:
  - `rf_run` with `root` set to a second project attaches that project's rule;
  - editing `hints.toml` takes effect on the next call;
  - a broken per-root file warns once and still returns the built-in hints;
  - `--hints-file` wins over the per-root file.

## 5. Docs and verification

- [x] 5.1 Update `docs/RELEASE_NOTES_v2.0.0.md` to robotcode `>= 2.9.0.dev230`.
- [x] 5.2 Add a docs test checking that every `robotcode ... 2.9.0.devNNN` floor in README, `docs/` and the release
  notes equals `MIN_ROBOTCODE`.
- [x] 5.3 Check that `docs/CONFIGURATION.md`'s per-call hints sentence now matches the behaviour, and add that an
  edited `hints.toml` applies without a restart.
- [x] 5.4 Run the full test suite, `ruff` and `mypy src`. Then by hand, in PowerShell 7, run the client-mode batch
  and `.save` commands returned by a real client-mode server.
