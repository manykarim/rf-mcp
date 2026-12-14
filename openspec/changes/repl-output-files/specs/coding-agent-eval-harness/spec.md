## ADDED Requirements

### Requirement: Graders count output read back from saved files
The process graders SHALL report, per run, the number of calls and the characters of their results for file reads and searches whose arguments name a path inside rf-mcp's saved-output folder (`rf-mcp/` in the output folder). This covers read tools, search tools and shell commands, for Claude Code, Codex and agy transcripts alike. Before/after comparisons SHALL add these characters to the REPL output characters.

#### Scenario: Agent greps a saved snapshot
- **WHEN** a run's transcript has a shell call `grep -n -i "make" results/rf-mcp/repl-1a2b/003-snapshot.yml` whose result is 240 characters
- **THEN** the run's metrics count 1 saved-file read and 240 characters read back

#### Scenario: Unrelated reads
- **WHEN** the agent reads `tests/web/insurance.robot`
- **THEN** that read does not count as a saved-file read
