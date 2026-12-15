## MODIFIED Requirements

### Requirement: Scoped test and task execution via robotcode robot
The system SHALL expose an `rf_run` tool that executes suites, tests, or tasks via `robotcode robot`, supporting selection by exact longname (`-bl`), tag (`-i`/`-e`), test metadata (`-btm`/`-ebtm`), RPA mode (`--rpa`), profile (`-p`), variables (`-v`), and wrapper (`--wrapper`).

#### Scenario: Execute a single test by longname preserving parent suite setups
- **WHEN** an agent calls `rf_run` with `by_longname=["MyProject.Auth.Valid Login"]` and `profile="ci"`
- **THEN** the system executes `robotcode -r <root> -p ci robot -bl "MyProject.Auth.Valid Login"` so parent `__init__.robot` setups and variables are applied

#### Scenario: Selection guard against single-file runs
- **WHEN** an agent calls `rf_run` or `rf_debug` with `paths` naming a single `.robot` file that lies inside the project's configured `paths`, or combines such a file path with `by_longname`
- **THEN** the response carries a `warning` explaining that the file becomes the top suite (parent `__init__.robot` setup and variables are skipped, and longnames lose their `Tests.` prefix) and names the equivalent `by_longname` selection taken from `rf_discover`

#### Scenario: Selection guard for a Markdown suite file
- **WHEN** an agent calls `rf_run` with `paths` naming a single `.robot.md` file that lies inside the project's configured `paths`
- **THEN** the response carries the same `warning` as for a `.robot` file, naming the equivalent `by_longname` selection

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

#### Scenario: Message length for summary, show and diff
- **WHEN** an agent calls `rf_results` with `action="summary"`, `"show"` or `"diff"` and `message_chars=400`
- **THEN** the system passes `--message-chars 400` to that subcommand, and the tool describes `message_chars` as applying to all three

#### Scenario: Result file is selected with -o, never positionally
- **WHEN** an agent wants to inspect a specific result file such as `results/output.xml`
- **THEN** `rf_results` accepts it only via `output_path` (emitted as `-o <file>` after the subcommand), exposes no generic positional `paths` list, and a value ending in `.xml`/`.json` passed anywhere else is rejected with a message naming `output_path`

#### Scenario: Diff against an explicit baseline
- **WHEN** an agent calls `rf_results` with `action="diff"`, `baseline="baseline/output.xml"`, and `only="new-failures"`
- **THEN** the system runs `robotcode -f json results diff baseline/output.xml --only new-failures` using the dedicated `baseline` parameter (not the generic `paths` list)

#### Scenario: rf_results is not advertised as read-only
- **WHEN** a client lists tools
- **THEN** `rf_results` has `readOnlyHint=false` and `destructiveHint=false`, so clients that auto-approve read-only tools ask before a merge or an extraction writes files
