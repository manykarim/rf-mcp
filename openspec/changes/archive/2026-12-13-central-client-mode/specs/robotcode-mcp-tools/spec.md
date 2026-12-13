# Spec Delta

## ADDED Requirements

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
