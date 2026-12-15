# Proposal

## Why

`repl-web-exploration` made REPL output concise but added `output="full"` to `rf_repl` and `rf_debug`. In its agent experiment (E1, 18 runs per side), small agents opted out before they had seen any reduced output:

- 167 of 356 sends used `output="full"`, and they produced 70% of the REPL output.
- gpt-6-luna set it from its first send in 4 of its 6 runs. It also set `timeout_seconds` on every call, so it fills in optional parameters.
- Haiku set it on its first `Get Aria Snapshot` in 2 runs. The description called `full` "unfiltered", and the reduced-snapshot note pointed to it.

As a result, REPL output per run rose 30% instead of falling 30%. Sends that kept the default averaged 612 characters, against 1,310 on `main`. Full output also prints each snapshot twice: once as the log line and once as the `=>` value.

The full text is still needed sometimes: the label of a field the reduction hid, the HTML of a page, an Appium element tree, an API response. Today the only ways to get it are `output="full"` and `find`, and `find` was never used. Anything over 20,000 characters is cut, whatever keyword produced it. Coding agents search files well with grep, `Select-String` or their own search tools. Playwright CLI and Playwright MCP's `browser_snapshot filename=` save snapshots to files for exactly this reason.

## What Changes

- **BREAKING (tool schema): remove `output` from `rf_repl` and `rf_debug`.**
  - Sends always use concise output.
  - A call that still passes `output` runs as before; the argument is ignored, not rejected.
  - Descriptions and notes no longer mention `output="full"`.
- **Large output goes to a file.** In a send, `wait` or `result` response, every log message or returned value longer than 1,500 characters is written in full to a file under the session's folder, in the project's robotcode output folder.
  - **What stays inline:** for an aria snapshot, the reduced snapshot. For anything else, a short head with its size.
  - **How the file is announced:** by its path and a one-line search hint (grep, or `Select-String` on PowerShell).
  - **Which output is covered:** every keyword, without a list, for example `Get Aria Snapshot`, `Get Page Source`, `Get Source`, `Log Source`, AppiumLibrary's element tree, `Evaluate JavaScript`, response bodies and `Log Variables`.
  - **What the file looks like:**
    - returned strings are unquoted, so the file holds the real text rather than a Python string literal;
    - dictionaries and lists are written as indented JSON;
    - HTML and XML with very long lines get a line break before each tag;
    - the extension follows the content (`.yml`, `.html`, `.xml`, `.json`, `.txt`).
- **Files only where the agent can read them.** Output goes to files when the server runs on stdio.
  - An HTTP server writes none, even on a loopback address: it may serve other machines through a proxy, and saved output can hold secrets that would stay on the server. The reduced snapshot and `rf_repl action="find"` stay the way to get details there.
  - A setting can turn files on or off, for example for a shared volume.
- **Housekeeping.**
  - The files folder ignores itself in git.
  - Each session keeps its last 50 files.
  - A session's folder is removed when the session is stopped.
  - The folders of sessions robotcode no longer lists (ended by an idle timeout, a lost client or a crash) are removed when a session starts or stops, and at server start.
- **Guidance.**
  - The `rf_repl` description, the reduced-snapshot note, the `rf-locators` skill and the REPL authoring reference say to search the saved file for a hidden element.
  - The response carries the paths in a new `output_files` field. The tools already take a `files` input for files to sync, hence the longer name.
- **Eval harness.** The grader counts the characters an agent read back from saved files (file reads and searches on paths in the files folder). The before/after comparison then measures what reached the model, not only what rf-mcp returned.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `agent-context-budget`:
  - New requirements for writing large session output to files, the file format, and when files are used.
  - The reduced-snapshot requirement points to the file instead of `output="full"`.
- `robotcode-mcp-tools`:
  - The requirement "Session sends choose concise or full output" is removed and replaced by one that ignores a passed `output`.
  - Session responses list saved files in `output_files`.
- `mcp-skills-provider`: the built-in guidance teaches searching the saved file.
- `coding-agent-eval-harness`: the grader counts characters read back from saved output files.

Three requirements modified or removed here are added by `repl-web-exploration`, which is not archived yet: the reduced-snapshot requirement, the `output` requirement and the scoped-snapshot guidance. Archive `repl-web-exploration` before this change.

## Impact

- **Code:**
  - `src/robotmcp/runner/concise.py`: picking out the large entries, the file format.
  - `src/robotmcp/runner/session_runner.py`: writing, cleanup, the `output_files` field.
  - `src/robotmcp/server.py`: the `output` parameter removed, descriptions.
  - `src/robotmcp/args.py`: ignoring `output`.
  - `src/robotmcp/config.py`: the files setting.
- **Skills:** `rf-locators/SKILL.md`, `rf-robotcode/references/repl-authoring.md`.
- **Harness:** `tests/e2e/agent_eval/graders.py`, the README, and `spike_snapshots.py` gains page-source and large-value statements.
- **Docs:** `docs/MCP_TOOLS.md` regenerated, release notes.
- **Disk use:** at most 50 files per session in the project's output folder (default `results/`).
  - These files can contain page or response content that is already sent to the model today.
  - The folder is git-ignored by a `.gitignore` inside it.
