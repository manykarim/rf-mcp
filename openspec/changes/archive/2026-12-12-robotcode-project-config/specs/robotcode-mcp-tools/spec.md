## ADDED Requirements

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

## MODIFIED Requirements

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
