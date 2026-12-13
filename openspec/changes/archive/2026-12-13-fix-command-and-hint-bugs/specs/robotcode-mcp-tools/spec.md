# Spec Delta

## ADDED Requirements

### Requirement: Saved paths and test names round-trip
`rf_repl action="save"` SHALL pass `save_path` and `test_name` to robotcode's `.save` command so that they arrive unchanged, including spaces, single quotes, double quotes and Windows backslashes, in both `server` and `client` mode.

#### Scenario: Path with a space
- **WHEN** an agent saves with `save_path="tests/new suite.robot"`
- **THEN** robotcode writes `tests/new suite.robot`

#### Scenario: Test name with double quotes
- **WHEN** an agent saves with `test_name='Say "hi"'`
- **THEN** the saved file holds a test named `Say "hi"` and the session reports no quoting error

#### Scenario: Windows path with spaces
- **WHEN** an agent on Windows saves with `save_path` set to `C:\My Tests\login.robot` and `test_name` set to `It's Saved`
- **THEN** robotcode writes `C:\My Tests\login.robot` with a test named `It's Saved`

### Requirement: A merge with failed tests is a completed merge
`rf_results action="merge"` SHALL treat rebot exit codes 0 to 250, which count the failed tests in the merged result, as a completed merge. It SHALL return the instruction naming the merged file and how to inspect it, state the number of failed tests, and attach no hints. Exit codes above 250 SHALL be reported as errors with hints.

#### Scenario: Merge after a rerun that still fails
- **WHEN** an agent merges a pinned full run with a rerun in which 2 tests still fail
- **THEN** the response has exit code 2, an instruction `Merged into '<file>'` with the `rf_results(output_path=...)` call to inspect it, says 2 tests failed, and holds no hints

#### Scenario: Merge with an unreadable input
- **WHEN** an agent merges a file that is not a Robot Framework result
- **THEN** rebot exits 252 and the response carries the error output and hints, without a `Merged into` instruction
