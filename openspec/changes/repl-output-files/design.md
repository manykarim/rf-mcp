# Design

## Context

See proposal.md for why. The current state this design builds on (all from `repl-web-exploration`, not archived yet):

- **Output path of a session send.** `SessionRunner._execute_session_cmd` gets robotcode's console text for each part. For `send`, `wait` and `result` it:
  1. remembers the last aria snapshot for `find` (`_remember_snapshot`);
  2. applies `concise_output` when `output="concise"`;
  3. caps the text at `max_output_chars` (20,000).
- **Concise output.** `concise.py` parses the text into entries (`[ LEVEL ] msg` with continuation lines, `=> value`, other text). It drops routine INFO lines and repeated echoes, and reduces aria snapshots over 1,500 characters.
- **robotcode's echo is cut.** robotcode's REPL prints returned and assigned values through `reprlib`: `maxstring=200`, at most 20 list items and 50 dict items (`robotcode/repl/console_interpreter.py`). Log messages are printed whole. So a value that a keyword only returns, such as Browser's `Get Page Source` (it logs the source at DEBUG only), SeleniumLibrary's `Get Source` or `Evaluate JavaScript`, never reaches rf-mcp in full in any output mode.
- **The REPL keeps the last value.** It holds the last keyword's return value in `${_}`.
- **Spike (2026-12-14, scratchpad `spillspike/`):**
  - `Evaluate    __import__("pathlib").Path("v1.txt").write_text(str($_), encoding="utf-8")` wrote the whole 500-character value, where the echo showed 200 with `...` in the middle. A 40-item list assigned to `${d}` was written whole through `$_` too.
  - `.save` recorded both helper lines as test steps. robotcode records every input that parses and passes.
- **Transport.** The transport comes from `ServerConfig.transport`.
- **Output folder.** The project's output folder comes from `project_settings(root, profile).output_folder(root)`; robotcode's default is `results/`. `_ensure_output_dir` already creates it before a session starts.

## Goals / Non-Goals

**Goals:**
- A small agent can't turn the filter off. It gets the full text through a file it can search.
- Returned values longer than robotcode's echo become available in full, which no mode offers today.
- A remote server behaves as it does today, minus `output`.
- The tests that `.save` writes are the same as without this change.

**Non-Goals:**
- Changing `rf_run`, `rf_results` or `rf_doc` output.
- Saving returned values at an `rf_debug` stop. Log messages are covered there; returned values are left for later (see Open Questions).
- Serving the files as MCP resources.
- Choosing the agent's search tool. The hint names grep and `Select-String`; agents with their own search tools use those.

## Decisions

**D1. `output` is removed from the schema and ignored when sent.**
- **How:** a per-tool `RETIRED_ARGUMENTS` set in `args.py`, dropped by the existing `ArgumentAliases` middleware before validation: `{"rf_repl": {"output"}, "rf_debug": {"output"}}`. `run_repl` and `run_debug` lose the parameter, and concise output becomes unconditional for `send`, `wait` and `result`.
- **Why:** E1 showed agents set opt-out parameters before seeing any output. gpt-6-luna fills in optional parameters as a habit. FastMCP publishes every parameter, so there is no way to keep a hidden one.
- **Alternatives rejected:**
  - A warning in the description. gpt-6-luna set `timeout_seconds` on 16 of 16 calls whatever the description said.
  - Renaming the parameter (`detail=`). An attractive value is still there to be set.
  - Rejecting `output`. A call that worked yesterday would fail, and small agents give up on validation errors (see the `rf_results path=` history in `args.py`).

**D2. Large log entries are saved while the output is parsed.**
- **How:** `concise_output(text, passed, saver)` gets an optional `saver` callback. Each entry is handled in this order:
  1. routine-line drop (passed parts only);
  2. repeated-echo drop;
  3. if the entry's message is over 1,500 characters (`SNAPSHOT_LIMIT`) and a saver is given: `path = saver(message, kind)`, and the entry becomes its stand-in.

  This applies to failed parts too: a failure message can carry a whole HTML dump.
- **Stand-ins:**
  - aria snapshot: the reduced snapshot, then the note `(rf-mcp: N of its lines are hidden; the full snapshot is in <path>)`;
  - anything else: the first lines up to 300 characters, then `... (48,213 characters, 1,204 lines; full text in <path>)`.
- **Search hint:** it goes once per response in `instruction`, not after every stand-in. Example: `Search saved output instead of reading it whole: grep -n -i "<text>" "<path>"`, plus `Select-String -Path "<path>" -Pattern "<text>"` when the server runs on Windows.
- **Order relative to the cap:** saving happens before `truncate_text`, so a 200k element tree becomes a 300-character stand-in and the cap no longer cuts the useful part.
- **`find`:** `_remember_snapshot` is unchanged, so `find` keeps working, including when files are disabled.

**D3. Cut return values are saved by one helper statement after the part.**
- **Detection:** after a passed `rf_repl` part (send, or wait/result of a send), rf-mcp looks for cut echoes in the part's text. An echo is cut when its repr is at least 190 characters and contains reprlib's `...`. The lines checked are `=> <repr>` and robotcode's assignment line `${name} = <repr>`.
  - A false positive (a value that really contains `...`) only costs one unneeded file.
- **What is saved:**
  - the part's last `=>` value, through `$_`;
  - every assigned variable whose line was cut, through `$name`.
  - An unassigned value that is not the last one can't be reached. Its stand-in says to assign it to a variable.
- **The helper:** one `Evaluate` line per part, sent as its own part right after. Its shape:
  ```
  Evaluate    (<write $_ to "C:/.../rf-mcp/repl-1a2b/004-html.html">, <write $rows to ".../005-json.json">, $_)[-1]
  ```
  The writes are a small inline expression that, for each target:
  - writes `str(v)` for strings, and `json.dumps(v, indent=2, ensure_ascii=False, default=str)` for dicts, lists and tuples (falling back to `str`), to the given path;
  - then returns `$_` so that `${_}` keeps its value.

  Paths use forward slashes, because Robot Framework reads `\U` in `C:\Users` as an escape.
- **Its output:** the helper's output (`=> ...` echo) is dropped from the response. Its failure becomes a `warning`, and the stand-in falls back to the cut echo plus a note.
- **Cost:** one more session call per part with a cut value, measured in E0.
- **Alternatives rejected:**
  - Appending the helper to every statement: it catches only the last value, adds work to every send, and changes the recorded input.
  - Rewriting the agent's statement to assign each keyword's value: invasive with `FOR`/`IF` blocks.
  - A helper that fails on purpose so that `.save` skips it: robotcode marks the input failed, and libraries can react to failures (run-on-failure).
  - An upstream robotcode dot-command: see Open Questions. Dot-commands are not recorded by `.save`.

**D4. `.save` output is cleaned of helper lines.**
- **How:** every helper line contains the session's file folder (`/rf-mcp/<session id>/`). After `rf_repl action="save"`, or a send part that is a `.save` command, has written its file, rf-mcp removes from that file every line that holds that folder, and rewrites the file only when something was removed.
- **Why it works:** a session holds one robotcode test, and `.save` renders one entry per input, so each helper is exactly one line. `.save -a` (append) is covered, because the path is session-specific.
- **Alternative rejected:** remembering the exact helper texts. The folder marker is simpler and survives a restart of rf-mcp.

**D5. Files live in the project's output folder and appear only where the agent can read them.**
- **Location:** `<output folder>/rf-mcp/<session id>/NNN-<kind>.<ext>`, where:
  - `NNN` counts up per session;
  - `kind` is `snapshot`, `html`, `xml`, `json` or `text`;
  - the extension is sniffed from the content: the aria `Aria Snapshot:` entry gives `.yml`; a text starting with `<?xml` or `<hierarchy` gives `.xml`; `<` with an html tag gives `.html`; a value written as JSON gives `.json`; anything else gives `.txt`.

  `<output folder>/rf-mcp/.gitignore` holds `*`.
- **Why the output folder:** it is inside the workspace, and Codex's `workspace-write` sandbox and agy read the workspace. Browser already writes `playwright-log.txt` and screenshots there, and Robot Framework projects usually ignore it. The `.gitignore` covers projects that don't.
- **Reformatting:** HTML and XML with a line over 1,000 characters are rewritten by rf-mcp after saving, with `re.sub(r">\s*<", ">\n<", text)`. The file is for searching, not for rendering.
- **When files are on:** `ServerConfig.output_files: Literal["auto", "on", "off"] = "auto"` (`--output-files`, `RF_MCP_OUTPUT_FILES`).
  - `auto` means on for `transport == "stdio"` only. A first version also turned files on for http/sse bound to a loopback host. It was dropped after the privacy check (below): a server behind a reverse proxy on the same host is bound to loopback, serves other machines, and would keep their output.
  - In client mode the agent runs robotcode itself and sees the output directly, so nothing changes there.

**D6. Bounds.**
- **Per session:** keep the newest 50 files; the oldest beyond that is deleted when a new one is written.
- **On stop:** `action="stop"` deletes the session folder.
- **Sessions that ended without a stop** (idle timeout, a lost client, a crash): every session start and stop, and the server start, deletes the folders under each `rf-mcp` folder the server has seen whose session `robotcode session list` no longer shows. `list` covers every project of the user, so another server's live session is kept. robotcode is asked only when a folder exists. When it cannot list its sessions, only folders whose newest file is older than 24 hours are deleted. The server-start sweep runs in a thread beside the start-up.
- **On write errors:** an `OSError` leaves the entry inline (reduced snapshot plus the `find` note, or the cut echo), and adds a `warning`.

**D7. Response and guidance.**
- **Response:** `SessionResult.output_files: list[str] | None`, serialized only when set, holds absolute paths in output order. It is not named `files`, because `rf_repl` and `rf_debug` already take a `files` input (files synced to the server).
- **`rf_repl` description:** "output='full' is unfiltered" is replaced by "Output over 1,500 characters is saved to a file named in the response: search it (grep -n, Select-String) rather than reading it whole". The description stays at or under 600 characters (the existing test).
- **Skills:**
  - the `rf-locators` Browser row adds the search command next to the scoped snapshot and `find`;
  - `repl-authoring.md` gets a short "Large output" section covering page source, `Log Source` and JS results: assign the value to have it saved, then search the file.

**D8. Measurement.**
- **E0, deterministic:** `spike_snapshots.py` adds:
  - `Get Page Source` on SauceDemo and Tricentis;
  - `${rows}=    Evaluate JavaScript` returning all form fields;
  - a reduced whole-page snapshot.

  It records inline characters, files written, file sizes, the longest line in each file, and the time of the helper call. Compare against the stored `e0-main.json` and `e0-branch.json`.
- **E1, agents:** the same 3 scenarios, 3 agents and 2 repetitions as before (18 runs), with `--guard --parallel 2`. Compare against the stored E1 `main` and `repl-web-exploration` results from the same day.

  | metric | target |
  |---|---|
  | REPL output plus characters read back from saved files, per run | at least 30% below `main` (16,778) |
  | inspection characters, including file reads | at least 40% below `main` (14,173) |
  | passed runs | at least 15/18 |
  | failed sends per run | not above `main` (3.4) |
  | median turns and median wall time | not above `repl-web-exploration` (34 / 163 s) |

  Also reported: sends that still pass `output`; saved files read whole (a read without offset or limit, or `cat`/`Get-Content` with no filter); `find` calls.

## Risks / Trade-offs

- **[Agents read whole files and lose the gain]** → The hint gives a concrete search command. E1 counts whole-file reads, and file-read characters count against the target, so moving text from one channel to another doesn't count as a win.
- **[The helper adds a round trip]** → It runs only for parts with a cut value, and E0 measures it. If it's slow, an upstream dot-command (Open Questions) removes it.
- **[`.save` cleanup misses a line]** → A helper is a single line containing a unique folder. A test runs `.save` after a page source and checks the file. A missed line would still run, because the helper only writes a file.
- **[Secrets on disk]** → The content already goes to the model today. The files sit in the git-ignored output folder, are bounded at 50 per session, and are removed on stop or once robotcode no longer lists the session. HTTP servers write none by default.
  - **Privacy check (2026-12-14):** a fake secret was typed and logged through a remote server in Docker, and the container's filesystem and logs were searched for it.
    - A central client-mode server stored nothing (`docker diff` empty).
    - A server-mode runner kept the synced suite and `rf_run`'s `output.xml` and `log.html` (Browser's `Fill Text` logs the text), with or without this change.
    - With `--output-files on`, a session that was not stopped also kept its saved files. That led to `auto` = stdio only and the sweep of ended sessions. `docs/DOCKER.md` lists what a runner keeps.
- **[Snapshot files only under a local server]** → Remote servers keep the reduced snapshot and `find`. `--output-files on` covers shared volumes.
- **[Content sniffing picks the wrong extension]** → It only affects the file name. The content is the same.
- **[`${_}` changes when the helper fails mid-way]** → The helper returns `$_` as its last step. If it raises, the input fails, and robotcode should leave `${_}` as it was, because `set_last_result` runs only after a keyword returns. A test checks this.

## Migration Plan

- **Schema:** `output` disappears from the `rf_repl` and `rf_debug` schemas. Callers that still send it keep working (D1). Noted in the 2.0 release notes next to the session-output bullets.
- **Rollback:** `--output-files off` restores inline output with the reduced snapshot and `find`.
- **Order:** archive `repl-web-exploration` before this change; this change modifies one of its requirements and removes another.

## Open Questions

- **An upstream robotcode dot-command** (such as `.dump <variable> <file>`) would save a value without a recorded statement and without the `.save` cleanup. If robotcode adds one, D3/D4 can switch to it behind a version check, with no spec change.
- **Returned values at an `rf_debug` stop.** `${_}` behaves differently there. This is left until an agent run shows the need.
- **The 1,500-character threshold** is reused from snapshot reduction. E1 can show whether a lower one for non-snapshot values would help.

### E0 result (2026-12-14, `spike_snapshots.py`, same day and machine for all three)

| | `main` (7a8b759) | `repl-web-exploration` | this change |
|---|---|---|---|
| `Get Page Source`, SauceDemo inventory | 204 characters, cut echo | 204, cut echo | 405 inline; `002-html.html` with the whole source: 18,813 characters, 232 lines |
| `Get Page Source`, Tricentis form | 204, cut echo | 204, cut echo | 405 inline; `004-html.html`: 72,658 characters, 920 lines, longest line 805 |
| `${rows}=    Evaluate JavaScript` (36 form fields) | 266, cut | 223, cut | 463 inline; `005-json.json`: 5,428 characters, 320 lines |
| whole-page snapshots (SauceDemo inventory / Tricentis) | 3,147 / 3,611 | 1,704 / 2,069 | 1,798 / 2,163 (the note names the file; full text saved, all 24 / 40 controls inline) |
| `#insurance-form` snapshot (1,497 characters) | 1,772 | 1,522 | 1,522 (under the limit: unchanged, no file) |
| all statements, inline | 16,575 | 10,662 | 11,492 (−31% against `main`, +8% against `repl-web-exploration`) |
| seconds of a send with a saved cut value | 1.1 | 1.1 | 2.2–2.3 |

- **Helper cost:** the helper call costs about 1.1 to 1.2 s per send with a cut value, above the 1 s mark. It is paid only for sends that return a long value, which happens a few times per run, but an upstream dot-command (first question above) would remove it.
- **Bug found by E0:** the first E0 run caught a bug. A snapshot just under 1,500 characters was saved as a generic log message, because the `Aria Snapshot: ` prefix pushed the entry over the limit, and it came back as a 300-character head with 1 of 17 controls. Fixed, and covered by a unit test.
- **Long lines that remain:** the SauceDemo source keeps one 2,710-character line: inline script or style text without tags, which the tag split cannot break up.

### E1 result (2026-12-14; details in `tests/e2e/agent_eval/README.md`, "Long output in files")

Targets missed:
- total characters per run: +24% against `main`, target −30%;
- inspection characters: +32%, target −40%;
- passed runs: 11/18, target 15;
- failed sends per run: 5.3, against 3.4 on `main`.

Targets met: median turns (25.5) and wall time (128 s) are below `repl-web-exploration`.

What the numbers show:
- **Per send, the change works.** REPL output is 592 characters per send, against 1,319 on `main`. Failed sends per send are 0.17, against 0.27. No call can opt out any more; 204 did on `repl-web-exploration`. Without gpt-6-luna the median total per run is −31% against `main`.
- **The means are decided by gpt-6-luna's step size.** It made 59.5 sends per run (12.5 on `main`), and two Tricentis runs make up 49% of the output.
- **The pass-rate drop comes from authoring mistakes** on Tricentis (1/6), not from hidden output. Only 1 failure message was saved across all runs.

Follow-ups, outside this change's specs:
- Nudge many small passing sends as well. The batching nudge today counts only one-line sends.
- A larger sample on Tricentis (n=2 per agent swings between 1/6 and 4/6).
- The upstream dot-command above.
