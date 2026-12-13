# Spec Delta

## MODIFIED Requirements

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
