# robotcode-mcp-tools Specification

## Purpose
Defines the core `robotcode`-backed MCP tool surface for discovering, analyzing, documenting, executing, inspecting, interactively exploring (`session start repl`), debugging (`session start debug`), and diagnosing Robot Framework suites and tasks.

## Requirements
### Requirement: Suite, metadata, and configuration discovery via robotcode
The system SHALL expose an `rf_discover` tool that queries `robotcode` (`discover`, `config`, and `profiles`) in JSON format to return suites, tests, tasks, tags, test metadata (`metadata --values`), profiles, and resolved project configuration without executing tests.

#### Scenario: Discover tests and longnames in a workspace
- **WHEN** an agent calls `rf_discover` with `action="tests"` and a workspace root
- **THEN** the system invokes `robotcode -r <root> -f json discover tests` (or returns the equivalent client command in `client` mode) and returns the discovered test items including their `longname`, source path, and line number

#### Scenario: Discover test metadata keys and values
- **WHEN** an agent calls `rf_discover` with `action="metadata"` and `include_values=True`
- **THEN** the system invokes `robotcode -r <root> -f json discover metadata --values` and returns the metadata keys and values defined across the suite tree

#### Scenario: Inspect available robot.toml profiles
- **WHEN** an agent calls `rf_discover` with `action="profiles"`
- **THEN** the system returns the list of profiles configured in `robot.toml` / `pyproject.toml` via `robotcode -r <root> -f json profiles list`

#### Scenario: Show the effective configuration of a profile
- **WHEN** an agent calls `rf_discover` with `action="profile_show"` and `profile="ci"`
- **THEN** the system runs `robotcode -r <root> -p ci -f json profiles show` (the effective config, unlike `config show`, which applies no profile)

#### Scenario: Search tests and aggregate tags instead of grepping
- **WHEN** an agent calls `rf_discover` with `action="tests"` and `search="Open Browser"`, or with `action="tags"`, or with `action="files"`
- **THEN** the system passes `--search "Open Browser"` / runs `discover tags` / runs `discover files` respectively, so the agent never needs to grep `.robot` files

#### Scenario: Read several project files in one call
- **WHEN** an agent calls `rf_discover` with `action="read"` and `paths=["robot.toml", "resources/*.resource", "docs/conventions.md"]`
- **THEN** the system returns the text of every matching file under the project root in one response (each file once, keyed by its root-relative path, truncated at the stated output limit with the files left out named), refuses paths outside the root, and runs no robotcode command (2026-11-06 demoshop sweep: tool-only agents spent 9-18 turns per run on one `Read` each, 109 of 327 tool turns, where a shell agent used one `cat`)

### Requirement: Compact, non-duplicated tool responses
The system SHALL return each payload once. When `robotcode` JSON output is parsed into `data`, the raw `stdout` SHALL be omitted. In `server` mode `shell_command` SHALL be omitted. `rf_discover action="tests"|"tasks"` SHALL project each item to `longname`, `relSource:lineno`, and `tags` by default (`verbose=true` returns the full robotcode item). Large text output SHALL be truncated with a stated limit and a pointer to a narrower query.

#### Scenario: Discover tests response size
- **WHEN** an agent calls `rf_discover action="tests"` on a project with 7 tests
- **THEN** the response contains each longname, source:line, and tags once, contains no `stdout` copy of the JSON, contains no `id`/`uri`/`range`/absolute `source` fields, and is no larger than 2x robotcode's text output for the same query

#### Scenario: Server-mode response has no client command
- **WHEN** any tool runs in `server` mode
- **THEN** the response contains `command` (for transparency) but no `shell_command`

### Requirement: Tool descriptions route the agent by intent
Each `rf_*` tool description SHALL begin with a "Use when" sentence naming the intents it serves and the anti-pattern it replaces, and each parameter SHALL carry a one-line description. Agents such as Claude Code defer MCP tool schemas behind tool search, so these descriptions and the server `instructions` decide whether the agent picks an `rf_*` tool.

#### Scenario: Descriptions name the replaced anti-pattern
- **WHEN** a client lists tools
- **THEN** `rf_discover` says to use it instead of grepping `.robot` files, `rf_results` says it is the first step for "why did X fail?" instead of reading `output.xml`, `rf_analyze` says to run it before any run and for checks without running, `rf_debug` says to use it for any real failing test, and `rf_repl` says to use it for exploring with no existing test in play

#### Scenario: Agent chooses rf_results for a failure question
- **WHEN** an agent with `rf-mcp` connected (and Bash blocked) is asked "why did test X fail?" in a project with a recorded `output.xml`
- **THEN** the agent calls `rf_results` before reading project files and does not `Grep`/`Read` `output.xml` (measured by the agent usefulness evaluation for Haiku 5.5 and Sonnet 5.5)

#### Scenario: Descriptions carry common mistakes and stay short
- **WHEN** a client lists tools
- **THEN** each `rf_*` description names at least one common mistake it prevents (for example "`Run Keywords` cannot assign variables - send several lines instead") and is at most 600 characters long

### Requirement: Tolerant arguments for weak models
List parameters SHALL accept a JSON array string, a comma-separated string, or a single string in place of a list, and enumerated parameters SHALL accept values case-insensitively, without changing the published JSON schema. All tools SHALL name their sub-operation selector `action`.

#### Scenario: String in place of a list
- **WHEN** an agent calls `rf_discover` with `include_tags="smoke"`, `include_tags="[\"smoke\"]"`, or `include_tags="smoke,api"`
- **THEN** the call succeeds with `["smoke"]` or `["smoke", "api"]` instead of a `list_type` validation error

#### Scenario: Enum value in another case
- **WHEN** an agent calls `rf_results` with `action="Summary"`
- **THEN** the call runs `results summary` instead of failing with a `literal_error`

#### Scenario: Same selector name on every tool
- **WHEN** a client lists tools
- **THEN** every tool that has sub-operations selects them with a parameter named `action` (no `kind` or `mode`), so an agent that learned one tool does not call another with an unknown argument (Haiku called `rf_doc(kind="keyword")` and got `unexpected_keyword_argument`)

### Requirement: Headless static analysis via robotcode analyze
The system SHALL expose an `rf_analyze` tool that executes `robotcode -r <root> -f json analyze code` on target files or directories and returns structured diagnostics (`file`, `line`, `character`, `severity`, `code`, `message`) and summary counts.

#### Scenario: Detect undefined keyword without running suite
- **WHEN** an agent calls `rf_analyze` on a `.robot` file containing an undefined keyword
- **THEN** the system explicitly passes `-r <root>` to `robotcode` and returns a `KeywordNotFound` diagnostic with exact 0-indexed line/column coordinates and error summary counts

#### Scenario: Analyze exit code is decoded as a bitmask
- **WHEN** `robotcode analyze code` exits with `3`
- **THEN** the response reports `has_errors=true` and `has_warnings=true` (bits 1 error, 2 warning, 4 info, 8 hint) instead of treating the exit code as a command failure, and runtime-oriented hints (for example "variable expanded by shell") are not attached to static diagnostics

#### Scenario: Find unused keywords and variables
- **WHEN** an agent calls `rf_analyze` with `collect_unused=true` and no paths
- **THEN** the system passes `--collect-unused` on the whole project

### Requirement: Project-aware keyword and library documentation via robotcode doc
The system SHALL expose an `rf_doc` tool that delegates to `robotcode -r <root> -f json doc` (`lib`, `keywords`, `keyword`) to resolve documentation for installed libraries, `.resource` files, and custom `.py` libraries using the project's `robot.toml` `pythonpath` and profiles.

#### Scenario: Retrieve exact signature and documentation for a keyword
- **WHEN** an agent calls `rf_doc` with `action="keyword"`, `library="Browser"`, and `pattern="Get Aria Snapshot"`
- **THEN** the system returns the keyword's arguments, types, defaults, return type, and documentation resolved via `robotcode doc keyword`

#### Scenario: Search keywords across a project resource file
- **WHEN** an agent calls `rf_doc` with `action="keywords"`, `library="resources/common.resource"`, and an optional filter pattern
- **THEN** the system returns matching keywords defined or imported in that resource file

#### Scenario: Search keywords by several synonyms
- **WHEN** an agent calls `rf_doc` keywords listing with `pattern=["upload", "file", "attach"]`
- **THEN** the system passes every pattern to `robotcode doc keywords <target> upload file attach` and returns the keywords whose name matches any of them, and the description tells the agent to try synonyms because matching is by name, not meaning

### Requirement: Scoped test and task execution via robotcode robot
The system SHALL expose an `rf_run` tool that executes suites, tests, or tasks via `robotcode robot`, supporting selection by exact longname (`-bl`), tag (`-i`/`-e`), test metadata (`-btm`/`-ebtm`), RPA mode (`--rpa`), profile (`-p`), variables (`-v`), and wrapper (`--wrapper`).

#### Scenario: Execute a single test by longname preserving parent suite setups
- **WHEN** an agent calls `rf_run` with `by_longname=["MyProject.Auth.Valid Login"]` and `profile="ci"`
- **THEN** the system executes `robotcode -r <root> -p ci robot -bl "MyProject.Auth.Valid Login"` so parent `__init__.robot` setups and variables are applied

#### Scenario: Selection guard against single-file runs
- **WHEN** an agent calls `rf_run` or `rf_debug` with `paths` naming a single `.robot` file that lies inside the project's configured `paths`, or combines such a file path with `by_longname`
- **THEN** the response carries a `warning` explaining that the file becomes the top suite (parent `__init__.robot` setup and variables are skipped, and longnames lose their `Tests.` prefix) and names the equivalent `by_longname` selection taken from `rf_discover`

#### Scenario: Pin a full run for multi-failure triage
- **WHEN** an agent calls `rf_run` with `output="full.xml"`, and later `rf_run` with `rerunfailed="results/full.xml"` and `output="rerun1.xml"`, then `rf_results` with `action="merge"` on both files
- **THEN** the system passes `--output`, `--rerunfailed`, and runs `robotcode rebot --merge` so the agent can follow the pinned-run workflow (upstream Workflow E)

### Requirement: Server-side results inspection and diffing via robotcode results
The system SHALL expose an `rf_results` tool that queries `output.xml` or `output.json` via `robotcode -f json results` (`summary`, `show`, `log`, `stats`, `diff`), supporting tag (`-i`/`-e`), longname (`-bl`), and metadata (`-btm`/`-ebtm`) filtering without loading raw XML into the agent context. Because `merge` and `extract_dir` write files, the tool SHALL NOT be annotated as read-only.

#### Scenario: Inspect failure log and extract embedded screenshots
- **WHEN** an agent calls `rf_results` with `action="log"`, `failed_only=True`, and `extract_dir` set
- **THEN** the system runs `robotcode -f json results log --failed --extract <dir>` and returns the structured failure messages and extracted image paths

#### Scenario: Search, sort, and depth-limit results without reading output.xml
- **WHEN** an agent calls `rf_results` with `action="log"`, `search="invalid credentials"`, `max_depth=2`, and `level="WARN"`, or `action="show"` with `sort="elapsed"`, or `action="stats"` with `by=["tag","suite"]`
- **THEN** the system passes `--search`, `--max-depth`, `--level`, `--sort`, and `--by` respectively

#### Scenario: Result file is selected with -o, never positionally
- **WHEN** an agent wants to inspect a specific result file such as `results/output.xml`
- **THEN** `rf_results` accepts it only via `output_path` (emitted as `-o <file>` after the subcommand), exposes no generic positional `paths` list, and a value ending in `.xml`/`.json` passed anywhere else is rejected with a message naming `output_path`

#### Scenario: Diff against an explicit baseline
- **WHEN** an agent calls `rf_results` with `action="diff"`, `baseline="baseline/output.xml"`, and `only="new-failures"`
- **THEN** the system runs `robotcode -f json results diff baseline/output.xml --only new-failures` using the dedicated `baseline` parameter (not the generic `paths` list)

#### Scenario: rf_results is not advertised as read-only
- **WHEN** a client lists tools
- **THEN** `rf_results` has `readOnlyHint=false` and `destructiveHint=false`, so clients that auto-approve read-only tools ask before a merge or an extraction writes files

### Requirement: Stateful multi-turn REPL exploration and suite export via robotcode session
The system SHALL expose an `rf_repl` tool (`start`, `send`, `wait`, `status`, `interrupt`, `list`, `save`, `stop`) backed by `robotcode -f json session` (`session start repl`, `session send`, `session wait`, `session status`, `session interrupt`, `session list`, `session stop`) that maintains live library instances, variables (`${_}`), and imports across turns and exports runnable `.robot` files via `.save`.

#### Scenario: Execute keywords across turns and export runnable suite
- **WHEN** an agent starts an `rf_repl` session (`robotcode -r <root> -f json session start repl`), sends `Import Library    Collections` and `${items}=    Create List    a    b` via `session send`, and calls `save` with `test_name="Verify List"` and `path="tests/list.robot"`
- **THEN** the session persists `${items}` across turns and writes `tests/list.robot` via `.save -t "Verify List" tests/list.robot` with `Library    Collections` hoisted into `*** Settings ***` and only passing statements in `*** Test Cases ***`

#### Scenario: Save keeping failed inputs for review
- **WHEN** an agent calls `rf_repl` `save` with `keep_failed=true`
- **THEN** the system sends `.save --keep-failed [-t "Name"] <path>` so failed statements are kept (commented) in the exported file

#### Scenario: Hot-reload modified Python library in REPL session via restart
- **WHEN** an agent edits a project Python library or `.resource` file during an open `rf_repl` session, calls `rf_repl` with `action="stop"` and the `session_id`, then calls `action="start"` with the same start options
- **THEN** the new session loads the edited code, and its `session_id` is the one the agent uses from then on; this stop and start replaces the `restart` action, because robotcode 2.9.0.dev214 removed `session restart`

#### Scenario: Capture native ARIA snapshot in REPL
- **WHEN** an agent sends `Get Aria Snapshot    css=body` inside an `rf_repl` session with `Browser` imported
- **THEN** the session returns the native Playwright ARIA YAML snapshot and assigns it to `${_}`

#### Scenario: Batch several statements in one send
- **WHEN** an agent sends a `statement` of several lines (or a `GROUP    name` ... `END` block)
- **THEN** the statements run in order in one call and stop at the first failure with `status="failed"` and the failing message, and a contract test pins this `robotcode session send` behaviour (its help text describes INPUT as one whole input)

#### Scenario: rf_repl description teaches batching and inspection
- **WHEN** a client lists tools
- **THEN** the `rf_repl` description says that several lines run in one send and stop at the first failure, that FOR/IF/TRY blocks go in one send, and names the inspection inputs `Get Aria Snapshot`, `.kw <text>`, `.doc`, `.vars --user` and `.imports` (2026-11-05 guidance-only experiment: Haiku T1 went from 79 single-line sends / 125 turns / $0.56 to 10 sends / 50 turns / $0.19)

### Requirement: Stateful multi-turn live test debugging via robotcode session debug
The system SHALL expose an `rf_debug` tool (`start`, `send`, `wait`, `status`, `result`, `interrupt`, `list`, `stop`) backed by `robotcode -f json session` (`session start debug`, `session send`, `session wait`, `session interrupt`, `session stop`) that pauses on uncaught failures or breakpoints, defaults to `--output NONE --log NONE --report NONE`, and supports stack/variable inspection, stepping, and live keyword evaluation.

#### Scenario: Pause on uncaught test failure and evaluate fix in paused frame without overwriting output.xml
- **WHEN** an agent starts `rf_debug` targeting a failing test with `by_longname=["MyProject.Auth.Valid Login"]` and sends `.where`, `.vars --user`, and a candidate keyword at the stop
- **THEN** the system starts `robotcode -r <root> -f json session start debug --output NONE --log NONE --report NONE -bl "MyProject.Auth.Valid Login"`, pauses before stack unwinding without overwriting the workspace's existing `output.xml`, returns the live call stack and frame variables, and executes the candidate keyword against the live paused context

#### Scenario: Break-control options map to real robot-debug flags
- **WHEN** an agent calls `rf_debug` `start` with `no_break_on_exception=true`, `break_on_failed_test=true`, or `break_on_failed_suite=true`
- **THEN** the system passes `--no-break-on-exception`, `--break-on-failed-test`, or `--break-on-failed-suite` respectively, and the debug run starts (no `option ... not recognized`, exit `252`)

#### Scenario: Session status reflects the run's exit code
- **WHEN** `robotcode session start debug` returns `{"status":"passed","exit_code":252}` because the run could not start
- **THEN** `rf_debug` reports `status="error"` with `run_exit_code=252` and the robotcode error text, not `status="passed"`

#### Scenario: Batch keyword lines and debugger commands in one send
- **WHEN** an agent sends `"${y}=    Set Variable    ${x}-b
Log    ${y}
.vars --user
.where"` to a paused `rf_debug` session
- **THEN** the system sends the keyword lines as one `session send` (they run in order in the paused frame and stop at the first failure) and each dot-command as its own `session send`, returns the outputs in order in one response, stops at the first failed part, and the `rf_debug` description teaches this batching (2026-11-06: `session send` runs keyword lines in a debug session like the REPL, but a `.vars` line inside a batch fails as `No keyword with name '.vars --user' found`; Sonnet T3 spent 24 turns on single `Evaluate JavaScript` probes)

#### Scenario: Wait on or interrupt a long-running debug or REPL turn
- **WHEN** a `send` or `start` action exceeds `--timeout` and `robotcode session` returns exit code `124` (`status="running"`)
- **THEN** the agent can call `rf_debug` or `rf_repl` with `action="wait"` (`robotcode -f json session wait <id>`) to collect the remaining output or `action="interrupt"` (`robotcode session interrupt <id>`) to pause/cancel execution

### Requirement: Sessions are reloaded by stop and start
`rf_repl` and `rf_debug` SHALL NOT offer a `restart` action, and SHALL NOT run `robotcode session restart`, which robotcode 2.9.0.dev214 removed. Their `action` descriptions and the `rf-robotcode` skill SHALL say that a session loads Python libraries and resource files once, and that edits take effect after `stop` and a new `start` with the same options. `rf-mcp doctor` SHALL NOT require a `session restart` subcommand.

#### Scenario: Action descriptions teach reloading
- **WHEN** a client lists tools
- **THEN** the `rf_repl` and `rf_debug` `action` descriptions list no `restart`, and say that edited libraries and resources take effect after `stop` and `start`

#### Scenario: A restart call is rejected
- **WHEN** an agent calls `rf_repl` or `rf_debug` with `action="restart"`
- **THEN** the call fails argument validation, the error lists the valid actions, and no `robotcode` command runs

#### Scenario: doctor accepts robotcode without session restart
- **WHEN** a user runs `rf-mcp doctor` with robotcode 2.9.0.dev230, whose `session` command has no `restart` subcommand
- **THEN** the report says robotcode meets the minimum version, and `restart` is not listed as a missing session subcommand

### Requirement: robotcode resolves the project configuration
In `server` mode the project settings SHALL be the ones robotcode resolves for the call's root and profile, from all
its configuration files and profiles. Without agent `paths`, the system SHALL NOT put its own path on the command
line, so robotcode uses the configured paths, or the project root when none are configured. The output folder and
configured paths the system uses itself SHALL be the ones robotcode reports.

#### Scenario: Paths configured in pyproject.toml
- **WHEN** a project's only configuration is `pyproject.toml` with `[tool.robot]` `paths = ["suites"]`, it also has a `.robot` file outside `suites`, and an agent calls `rf_discover action='tests'` without `paths`
- **THEN** only the tests under `suites` are listed

#### Scenario: Paths configured in a default profile
- **WHEN** a project's `robot.toml` sets `default-profiles = ["ci"]` and only `[profiles.ci]` sets `paths = ["suites"]`, and an agent calls `rf_run` without `paths`
- **THEN** only the suites under `suites` run

#### Scenario: No configured paths
- **WHEN** a project has no `paths` in any configuration file or profile, and an agent calls `rf_run` without `paths`
- **THEN** the suites under the project root run, as before

#### Scenario: Tags of a project without configured paths
- **WHEN** a project has no `paths` configured and an agent calls `rf_discover action='tags'` without `paths`
- **THEN** the tags of the tests under the project root are listed

#### Scenario: Paths given by the agent
- **WHEN** an agent calls `rf_run` with `paths=["tests/smoke"]` in a project whose configuration sets other `paths`
- **THEN** only `tests/smoke` runs

#### Scenario: Output folder of a project without output-dir
- **WHEN** an agent starts an `rf_repl` session in a project that configures no `output-dir`, with no `results` folder yet
- **THEN** the `results` folder exists when the session is ready, and `${OUTPUT DIR}` in the session names it

#### Scenario: Output folder computed by an expression
- **WHEN** a project's `pyproject.toml` `[tool.robot]` sets `output-dir` with `expr`, and an agent starts an `rf_debug` session
- **THEN** the folder that the expression gives exists before the run starts

#### Scenario: Merge default follows the output folder
- **WHEN** an agent calls `rf_results action='merge'` without `output_path` in a project that configures no `output-dir`
- **THEN** the merged result is written to `results/merged.xml`

#### Scenario: Selection warning with paths from pyproject.toml
- **WHEN** a project sets `paths = ["suites"]` only in `pyproject.toml` `[tool.robot]`, and an agent calls `rf_run` with `paths=["suites/a.robot"]`
- **THEN** the response carries the selection warning that names the equivalent `by_longname` selection

#### Scenario: Selection warning with paths from the call's profile
- **WHEN** a project sets `paths = ["suites"]` only in `[profiles.ci]`, and an agent calls `rf_run` with `profile="ci"` and `paths=["suites/a.robot"]`
- **THEN** the response carries the selection warning that names the equivalent `by_longname` selection

#### Scenario: Configuration that robotcode cannot read
- **WHEN** robotcode cannot report the configuration for a root, for example because a configuration file is not valid TOML
- **THEN** the call still runs and returns robotcode's own error. Only the session output folder, the merge default and the selection warning fall back to no output folder, `merged.xml` and no warning

#### Scenario: Output folder expression that fails
- **WHEN** a project's `output-dir` is an `expr` that raises an error, and an agent starts an `rf_repl` session
- **THEN** the session starts without the system creating an output folder, and no folder named after the expression text is created

### Requirement: Saved paths and test names round-trip
`rf_repl action="save"` SHALL pass `save_path` and `test_name` to robotcode's `.save` command so that they arrive unchanged, including spaces, single quotes, double quotes and Windows backslashes, in both `server` and `client` mode.

#### Scenario: Path with a space
- **WHEN** an agent saves with `save_path="tests/new suite.robot"`
- **THEN** robotcode writes `tests/new suite.robot`

#### Scenario: Test name with double quotes
- **WHEN** an agent saves with `test_name='Say "hi"'`
- **THEN** the saved file holds a test named `Say "hi"` and the session reports no quoting error

#### Scenario: Windows path with spaces
- **WHEN** an agent on Windows saves with `save_path` set to `C:\My Tests\login.robot` and `test_name` set to `It's Saved`
- **THEN** robotcode writes `C:\My Tests\login.robot` with a test named `It's Saved`

### Requirement: A merge with failed tests is a completed merge
`rf_results action="merge"` SHALL treat rebot exit codes 0 to 250, which count the failed tests in the merged result, as a completed merge. It SHALL return the instruction naming the merged file and how to inspect it, state the number of failed tests, and attach no hints. Exit codes above 250 SHALL be reported as errors with hints.

#### Scenario: Merge after a rerun that still fails
- **WHEN** an agent merges a pinned full run with a rerun in which 2 tests still fail
- **THEN** the response has exit code 2, an instruction `Merged into '<file>'` with the `rf_results(output_path=...)` call to inspect it, says 2 tests failed, and holds no hints

#### Scenario: Merge with an unreadable input
- **WHEN** an agent merges a file that is not a Robot Framework result
- **THEN** rebot exits 252 and the response carries the error output and hints, without a `Merged into` instruction

### Requirement: Client-mode results are reported with rf_report
The system SHALL expose an `rf_report` tool that takes the exit code and output of a command the agent ran from a
client-mode response, and returns what server mode would return for it: for a run, the outcome line and the failed
tests; on failure, matching hints and any failure-streak instruction. The response SHALL NOT echo the output and SHALL
mark the result as reported by the client.

#### Scenario: Reported failing run
- **WHEN** an agent ran a client-mode `rf_run` command whose output ends with `1 test, 0 passed, 1 failed` and lists `Report Back Check | FAIL |` with the message `MARK-8f8d01ec`, and calls `rf_report` with `operation="run"`, `exit_code=1` and that output
- **THEN** the response has the outcome `FAIL: 1 test, 0 passed, 1 failed. ...`, `failures` with `Report Back Check: MARK-8f8d01ec`, `reported_by_client: true`, and no copy of the output

#### Scenario: Reported passing run
- **WHEN** the agent reports `exit_code=0` with output ending in `2 tests, 2 passed, 0 failed`
- **THEN** the outcome is `PASS: 2 tests, 2 passed, 0 failed`, with no failures and no hints

#### Scenario: Reported failed REPL send
- **WHEN** the agent reports `operation="repl"`, `exit_code=1` and output `[ FAIL ] No keyword with name 'Clik' found.`
- **THEN** the response carries the hints the server-mode `rf_repl` would attach for that output

#### Scenario: Very large output
- **WHEN** the reported output exceeds the size the server parses
- **THEN** the server parses its beginning and end, still finds the final totals line, and says that the middle was skipped
