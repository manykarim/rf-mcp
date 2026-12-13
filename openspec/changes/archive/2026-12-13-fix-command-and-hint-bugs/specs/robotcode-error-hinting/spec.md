# Spec Delta

## ADDED Requirements

### Requirement: Hints come from the call's project
In `server` mode every tool that attaches hints SHALL use the rules of the call's project: the `--hints-file` when one is configured, else `<call root>/.robotframework/hints.toml`, else the built-in rules alone. A changed `hints.toml` SHALL take effect on the next call without a restart.

#### Scenario: Call into a second project
- **WHEN** a server started in project A receives `rf_run` with `root` set to project B, and only B's `hints.toml` defines a rule for `CorpAuthExpiredError`, and a test fails with that error
- **THEN** the response carries B's hint

#### Scenario: Edited hints file
- **WHEN** an agent adds a rule to `<root>/.robotframework/hints.toml` while the server runs, and the next `rf_repl send` fails with a matching error
- **THEN** that response carries the new hint

#### Scenario: Broken per-project hints file
- **WHEN** the call's project has a `hints.toml` that is not valid TOML
- **THEN** the call still returns the built-in hints, and its `warning` names the file and the parse error once until the file changes
