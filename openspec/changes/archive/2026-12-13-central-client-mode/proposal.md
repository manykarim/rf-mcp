# Proposal

## Why

Enterprises want to deploy one rf-mcp centrally, for every developer's agent, without it running Robot Framework
itself. Tests run where the developer chooses: on their machine, in a local container, or later on cloud runners.
Client mode already returns the commands, and robotcode is expected in each project's environment. The 2026-12-12
experiments ran a real central rf-mcp in client mode (Linux, in WSL) with five agents on Windows, robotcode only in
each project's `.venv`, and random values that could only be reported by really running robotcode:

- **It works for local work.**
  - Runs worked in 4 of 5 agents. Every MARK an agent reported back matched its `output.xml`.
  - Live REPL and debug sessions worked in Claude Code, OpenCode, Copilot CLI, and in Codex without its sandbox.
  - Antigravity and sandboxed Codex got correct values through the one-shot debug fallback.
  - A long-lived local container driven with `docker exec` kept REPL and debug sessions.
- **It loses what makes rf-mcp useful.** The central server never sees the result.
  - The outcome line, the failure list, automatic hints and failure streaks exist only in server mode.
  - Sent to `rf_diagnose`, the output of a failing run returned 0 hints and no outcome.
- **Agents go wrong in ways the instructions should prevent:**
  - Without robotcode on PATH, Claude Haiku ran `pip install --user robotcode`, then `--upgrade --pre`, into the
    global Python user site.
  - Six debug sessions were left open after the runs.
  - Copilot switched to the one-shot fallback while its live debug session was still waiting.
- **There is no supported way to run in a local container:**
  - a session started with `docker run --rm` is lost with the container;
  - on Windows, `wsl docker …` runs through a Linux shell, which expands `${x}` to nothing;
  - the `$env:` and `VAR=` prefixes set the environment of the shell, not of the container.

## What Changes

- **New tool `rf_report`.** In client mode, after a run or a failed session command, the agent sends the exit code and
  the output of the command it ran. The server returns what server mode returns:
  - the outcome line and the list of failed tests;
  - hints from the built-in rules and the central `--hints-file`;
  - the failure-streak nudge.
  The response does not echo the output. Reported results are marked as reported by the client, because the server
  cannot prove they came from a real run.
- The client-mode `rf_run` instruction asks for `rf_report` after the command. The `rf_repl` and `rf_debug` instructions
  ask for it after a failed send.
- **Failure streaks are counted per caller and project, in both modes.** The caller is the identity from
  `secure-remote-http` (`anonymous` without authentication), and the project is the call's root. Today one global
  counter is shared by everyone on a server.
- **Client-mode commands use the project's environment and never install software.** The instruction names the
  project's virtual environment (`.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe`) and `uv run robotcode` as the
  ways to find robotcode. It forbids installing or upgrading packages, and says to stop and tell the user when
  robotcode is missing or older than 2.9.0.dev230. A built-in hint recognizes `No such command 'session'` as a robotcode
  version that is too old.
- **Client-mode sessions are stopped and kept:**
  - After `start`, the instruction says to stop the session with `action='stop'` when the work is done.
  - The `rf_debug` fallback instruction allows the one-shot command only after a command for that session reported
    `No session '<id>' is open` or `Can't create the files of the session`. It names `robotcode session list` to check
    first.
- **Container target.** A new `container` argument on the tools that return commands (`rf_discover`, `rf_analyze`,
  `rf_doc`, `rf_run`, `rf_results`, `rf_repl`, `rf_debug`):
  - commands run with `docker exec` in a container that is already running;
  - the form `podman:<name>` uses Podman, and `wsl-docker:<name>` uses Docker in WSL on Windows via `wsl --exec`;
  - the environment variables go as `-e` options, and the working folder is `--container-root` (default `/work`);
  - in server mode, a call with `container` fails with an error.
- **Docs:**
  - the central deployment (`--mode client` with authentication) and the per-agent support found in the experiments;
  - a container setup: a long-lived container with the project mounted, and an example image with `robotcode[all]`.

## Capabilities

### New Capabilities

None. The behavior fits the existing capabilities.

### Modified Capabilities

- `robotcode-mcp-tools`: adds "Client-mode results are reported with rf_report".
- `hybrid-execution-modes`:
  - adds "Client-mode commands use the project environment and never install";
  - adds "Client-mode commands can run in a running container";
  - adds "Client-mode sessions are stopped after use";
  - adds "The debug fallback needs a closed session".
- `agent-context-budget`: modifies "Repeated failing runs point to rf_debug", which now applies to reported runs and
  counts per caller and project.
- `robotcode-error-hinting`: modifies "Automatic hinting in server mode and on-demand diagnosis in client mode", which
  now covers hints attached to `rf_report` and the too-old-robotcode hint.

## Impact

- **Depends on:**
  - `secure-remote-http`: the caller identity, and the client-mode lock against `target="server"`;
  - `fix-command-and-hint-bugs`: batched PowerShell commands.
  This change is applied after both.
- **Code:**
  - `src/robotmcp/server.py`: `rf_report`, the `container` argument, and keyed failure streaks.
  - `src/robotmcp/runner/cli_runner.py`: the outcome and failure parsing shared with `rf_report`, and the client-mode
    instructions.
  - `src/robotmcp/runner/session_runner.py`: the session instructions and the fallback rule.
  - `src/robotmcp/runner/shell_escape.py`: wrapping commands for a container.
  - `src/robotmcp/config.py`: `--container-root`.
  - `src/robotmcp/hints/builtin_rules.py`: the too-old-robotcode hint.
  - `src/robotmcp/skills/provider.py` (`build_server_instructions`): the client-mode workflow in the server
    instructions.
- **API:**
  - a new tool and a new optional argument on seven tools;
  - the client-mode instruction texts change;
  - streaks are no longer shared between callers.
- **Not in scope:**
  - **Proof that a run happened.** Reported output is trusted as the agent's report.
  - **Cloud runners behind the central server:** a later change; the experiments showed a proxy mount works.
  - **Changes in robotcode for sandboxed agents:** a configurable sessions folder, and session pipes that a sandboxed
    process may open.
  - **Reading the client's `.robotframework/hints.toml`:** the central server uses its own `--hints-file`.
