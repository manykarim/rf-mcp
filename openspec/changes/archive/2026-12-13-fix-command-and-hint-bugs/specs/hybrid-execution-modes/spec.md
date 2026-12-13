# Spec Delta

## ADDED Requirements

### Requirement: Batched client-mode commands run in both supported shells
When a client-mode `rf_repl` or `rf_debug` send holds several parts, the system SHALL return one `shell_command` that PowerShell 7 and bash both parse, that sets the agent environment variables before the first robotcode invocation, and that runs the parts in order and stops at the first part that exits non-zero.

#### Scenario: Two-part batch in PowerShell 7
- **WHEN** an agent sends a two-part statement (a keyword line and a `.vars --user` dot command) through `rf_repl action="send"` to a client-mode server with `shell="powershell"`, and runs the returned `shell_command` in `pwsh` against an open session
- **THEN** PowerShell parses it, both parts run in order, and the exit code is 0

#### Scenario: Two-part batch in bash
- **WHEN** the same send uses `shell="bash"` and the command runs in bash
- **THEN** both parts run in order and the exit code is 0

#### Scenario: The chain stops at a failing part
- **WHEN** the first part of a batch fails in either shell
- **THEN** the second part does not run and the command's exit code is non-zero
