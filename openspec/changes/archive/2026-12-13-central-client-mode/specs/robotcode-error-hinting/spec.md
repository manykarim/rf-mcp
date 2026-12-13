# Spec Delta

## MODIFIED Requirements

### Requirement: Automatic hinting in server mode and on-demand diagnosis in client mode
The system SHALL automatically attach matching hints to `rf_repl`, `rf_debug`, and `rf_run` responses when a failure occurs in `server` mode, SHALL attach the same hints to `rf_report` responses for failed client-mode commands, and SHALL expose an `rf_diagnose` tool so agents running `robotcode` locally in `client` mode can submit error output and receive identical hints. In client mode the hint rules are the built-in ones and the server's `--hints-file`.

#### Scenario: Agent diagnoses local robotcode error via remote MCP in client mode
- **WHEN** an agent running `robotcode` locally in `client` mode encounters a failure and passes the error output and keyword name to `rf_diagnose`
- **THEN** `rf_diagnose` returns up to 3 top-ranked `Hint` objects (`title`, `message`, `fix_examples`, `relevance`) formatted in native Robot Framework / `robotcode` syntax

#### Scenario: Reported failure gets the server-mode hints
- **WHEN** an agent reports a failed client-mode run with `rf_report` whose output holds `Element not found` from a Browser keyword
- **THEN** the response carries the same hints a server-mode `rf_run` with that output would attach

#### Scenario: Central team hints apply to reported runs
- **WHEN** a client-mode server started with `--hints-file team-hints.toml` receives an `rf_report` whose output matches a rule in that file
- **THEN** the response carries that rule's hint
