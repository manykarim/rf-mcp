# Design

## Context

- **Shell syntax:** `format_cli_command` (in `shell_escape.py`) puts the environment assignments in front of every
  command.
  - PowerShell: `$env:A="1"; $env:B="1"; ...; robotcode ...`.
  - bash: `A=1 B=1 robotcode ...`, which is a per-command prefix.
  - `SessionRunner._send_batch` joins the complete client-mode commands with `" && "`. bash accepts this; PowerShell 7
    reads `cmd1 && $env:A="1"; cmd2` and rejects the assignment after `&&`.
- **`.save` parsing:** robotcode's REPL splits dot-command arguments with
  `shlex.shlex(arg, posix=True, whitespace_split=True)` and sets `escape = ""`, so backslashes stay literal for Windows
  paths. Quotes group, a backslash escapes nothing, and adjacent quoted segments join.
  - `format_dot_save_command` appends the path bare and writes `-t "<name with \" escapes>"`. That breaks on spaces in
    the path and on `"` in the name.
- **Merge exit codes:** rebot exits with the number of failed tests (1-249), 250 for 250 or more, 251 for help, 252 for
  invalid data or options, 253 when stopped, and 255 for internal errors.
  - `CliRunner.execute` treats any non-zero code as failed and attaches runtime hints.
  - `rf_results` sets the `Merged into` instruction only on 0.
- **Hint engines:** `create_server` builds one `HintEngine` from `cfg.resolve_hints_file()` at start-up and gives it
  to `CliRunner` and `SessionRunner`. Only `rf_diagnose` builds a new engine from the call's root, and it rebuilds it
  on every call.

## Goals / Non-Goals

**Goals:**
- Fix the five bugs with the smallest code change, and add tests that would have caught them: real shells for the
  chain, robotcode's own tokenizer for `.save`, a real rebot run for the merge.

**Non-Goals:**
- Windows PowerShell 5.1 support: it has no `&&`, and it stays documented as untested.
- Re-reading the server instructions or project skills per call.
- Changing any tool's schema.

## Decisions

1. **In PowerShell the environment is set once per batch.**
   - A new `format_cli_batch(commands, shell)` in `shell_escape.py` builds the whole chain.
     - PowerShell: the environment prefix once, then the bare commands (`include_env=False`) joined with ` && `, as in
       `$env:A="1"; ...; cmd1 && cmd2`.
     - bash: the full commands joined with ` && `, as today. `A=1 cmd1 && A=1 cmd2` already parses, and each prefix
       stays scoped to its command.
   - `_send_batch` builds the batch from the parts' argument lists, not from the formatted strings, so the stdin pipe
     form (`... | robotcode`) never shows up mid-chain. Batched parts are always `session send` commands without stdin.
   - *Alternative:* wrapping each part in `& { ... }`. Rejected: it nests scopes, and it reads worse for agents that
     echo the command.
   - *Alternative:* `; if ($LASTEXITCODE -eq 0) { ... }`, which would also work in PowerShell 5.1. Rejected: it nests one
     level per part, 5.1 is a non-goal, and `&&` is already what the docs promise.

2. **One quoting helper for dot commands: `quote_dot_arg(value)`.**
   - It returns the value bare when it has no whitespace and no quotes. Otherwise it wraps the value in `"..."` and
     writes each `"` as `"'"'"`: close the quote, a single-quoted `"`, reopen the quote.
   - This was checked against robotcode's own `shlex` settings for `It's Saved`, `Say "hi"`, `C:\My Tests\a.robot` and
     a mix of both quote kinds.
   - It is used for `save_path` and `test_name`. The unit test imports robotcode's `_split_command_args` when it is
     available, so a change in robotcode's tokenizer fails the test, not the user.

3. **A completed merge is `0 <= exit_code <= 250`.**
   - In `rf_results`, a merge that exits in that range clears `hints` and sets the instruction. When the exit code is
     greater than 0, the instruction adds "It holds N failed test(s)".
   - The check stays in `server.py` next to the existing instruction, so `CliRunner.execute` keeps one meaning of
     "failed" for all commands. Hints are computed and dropped, which is a negligible cost.

4. **Hint engines per root, cached by the file's identity.**
   - `CliRunner.hints_for(root) -> HintEngine` resolves `cfg.resolve_hints_file(root)` and caches the engine under the
     key `(path, mtime_ns, size)`. With no file, it returns a shared engine with only the built-in rules.
   - `execute` and `SessionRunner` call it with the call's resolved root, replacing `self.hint_engine`. `rf_diagnose`
     uses the same method, so it stops rebuilding the engine on every call.
   - Load errors are kept per cache key. The first call that uses a broken file version adds them to `warning`. The
     start-up engine's errors still go into the server instructions as today.
   - *Alternative:* checking the mtime once per call without a cache. That re-parses TOML on every call, and the cache
     is a few lines.

5. **A docs test for version floors.** A test greps README, `docs/**/*.md` and the release notes for
   `robotcode[^\n]{0,40}2\.9\.0\.dev\d+` and checks that every match equals `MIN_ROBOTCODE`. Historical notes that
   must keep an old number can opt out with a marker comment.

## Risks / Trade-offs

- **The PowerShell environment assignments persist** in the agent's shell after the batch. → The same is true of every
  single client-mode PowerShell command today. The values are UTF-8 and agent flags.
- **The cache key uses mtime.** An edit within the timer resolution that keeps the same size is missed until the next
  change. → Size is part of the key. Editors write new files, and the risk is only a stale hint.
- **The tokenizer test depends on a private robotcode function.** → It is skipped when the import fails, and a fallback
  copy of the tokenizer settings is tested, so the behaviour is still pinned.
