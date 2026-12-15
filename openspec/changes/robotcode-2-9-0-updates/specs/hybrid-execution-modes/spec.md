## MODIFIED Requirements

### Requirement: The project's own robotcode is used when supported
When the chosen project environment is not rf-mcp's own and contains `robotcode` at or above rf-mcp's minimum version (2.9.0) with the `session` subcommands, the system SHALL run that `robotcode` directly. Otherwise it SHALL layer the `robotcode[all]` version rf-mcp itself runs onto the project interpreter with `uv run --no-project --python <interpreter> --with`, so that the project's libraries stay importable.

#### Scenario: Project venv without robotcode
- **WHEN** a global rf-mcp receives `rf_analyze` for a root whose `.venv` holds Robot Framework and RequestsLibrary but no `robotcode`
- **THEN** analysis reports no import error for `RequestsLibrary`, and the project's `.venv` still contains no `robotcode` afterwards

#### Scenario: Project pins an older robotcode
- **WHEN** a global rf-mcp receives a call for a root whose `.venv` holds `robotcode` 1.5.0
- **THEN** the call runs rf-mcp's pinned robotcode on the project interpreter, and the project's `.venv` still holds `robotcode` 1.5.0 afterwards

#### Scenario: Project has a supported robotcode
- **WHEN** a global rf-mcp receives a call for a root whose `.venv` holds a supported `robotcode`
- **THEN** that `robotcode` runs the call without uv

#### Scenario: Project robotcode below the minimum pre-release
- **WHEN** a global rf-mcp receives a call for a root whose `.venv` holds `robotcode` 2.9.0.dev230 with the `session` subcommands
- **THEN** the call runs rf-mcp's own robotcode on the project interpreter, and `rf-mcp doctor` for that root names robotcode 2.9.0.dev230 as found and rf-mcp's robotcode as layered onto it

### Requirement: One minimum robotcode version
rf-mcp's package requirement, the check that decides whether a project's robotcode is used, `rf-mcp doctor` and the install hints SHALL name the same minimum robotcode version.

#### Scenario: Doctor checks the same minimum
- **WHEN** a user runs `rf-mcp doctor` and the robotcode it checks is 2.9.0.dev230 with every subcommand rf-mcp calls
- **THEN** doctor reports that robotcode does not meet the minimum version and names 2.9.0

#### Scenario: Install hint names the minimum
- **WHEN** rf-mcp cannot start robotcode for a root and returns its install hint
- **THEN** the hint asks for `robotcode[all]>=2.9.0` and does not ask to allow pre-releases

### Requirement: Client-mode commands use the project environment and never install
Every client-mode response that carries a command SHALL instruct the agent to run it with the project's robotcode: on
PATH, in the project's virtual environment (`.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe`) or through
`uv run robotcode`. The instruction SHALL forbid installing or upgrading packages, and SHALL say to stop and tell the
user when robotcode is missing or older than the supported minimum.

#### Scenario: robotcode not on PATH
- **WHEN** an agent gets a client-mode `rf_repl` start command and its shell reports `robotcode: command not found`
- **THEN** the response it already has tells it to try the project's `.venv` and `uv run robotcode`, and not to run `pip install` or any other installer

#### Scenario: robotcode too old
- **WHEN** the agent reports a send whose output says `No such command 'session'`
- **THEN** the hints say the project's robotcode is older than 2.9.0 and that the user must update the project environment
