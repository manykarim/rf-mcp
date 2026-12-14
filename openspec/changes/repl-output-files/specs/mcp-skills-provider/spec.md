## ADDED Requirements

### Requirement: Built-in guidance teaches searching saved output
The built-in `rf-locators` skill and the REPL authoring reference SHALL say that output longer than 1,500 characters is saved to a file named in the response, and SHALL show how to search it with grep and with PowerShell's `Select-String` instead of reading it whole. The `rf_repl` description SHALL say that long output is saved to a file to search. None of them SHALL mention an `output` parameter.

#### Scenario: Locator skill
- **WHEN** an agent reads `skill://rf-locators/SKILL.md`
- **THEN** it finds a search command for a saved snapshot file, next to the scoped snapshot and `find`

#### Scenario: Tool description
- **WHEN** a client lists the tools
- **THEN** the `rf_repl` description mentions saved output files and does not mention `output='full'`
