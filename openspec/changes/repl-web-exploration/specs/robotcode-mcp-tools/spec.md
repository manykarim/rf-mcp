## ADDED Requirements

### Requirement: A REPL send imports the one library that provides a missing keyword
In `server` mode, when a REPL send fails with "No keyword with name 'X' found" and exactly one Robot Framework library installed in the project environment, and not yet imported in the session, provides `X`, the system SHALL import that library in the session, send the failed statement again once, and say in the response which library it imported.

#### Scenario: Browser is imported for New Browser
- **GIVEN** a REPL session in a project whose environment has Browser and SeleniumLibrary installed and no library imported
- **WHEN** the agent sends `New Browser    chromium    headless=True`
- **THEN** the system imports Browser, runs the statement again, and returns its result with a note that it imported Browser

#### Scenario: Ambiguous keyword is not imported
- **GIVEN** a REPL session with neither Browser nor SeleniumLibrary imported, both installed
- **WHEN** the agent sends `Go To    https://example.com`
- **THEN** the system imports nothing, returns the failure, and the response names Browser and SeleniumLibrary as libraries that provide `Go To`

#### Scenario: Keyword from no installed library
- **WHEN** a send fails with "No keyword with name 'Add Numbrs' found" and no installed library provides it
- **THEN** the system imports nothing and returns the failure unchanged, with any matching hints

#### Scenario: Only one retry
- **WHEN** the statement fails again after the import
- **THEN** the system returns that second failure and does not import or resend again

### Requirement: A REPL send with an unknown dot-command is refused before it runs
The system SHALL refuse an `rf_repl` send whose line starts with a dot-command that robotcode's REPL does not know, without starting a session command. The response SHALL list the REPL's dot-commands and, for a known mistake, the command to use instead.

#### Scenario: .lib
- **WHEN** the agent sends `.lib Browser`
- **THEN** the call fails without running, and the message suggests `.doc Browser` and lists the valid dot-commands

#### Scenario: Known dot-command passes
- **WHEN** the agent sends `.kw click`
- **THEN** the statement is sent to the session as before

### Requirement: A REPL or debug send with a `#` argument token is refused before it runs
The system SHALL refuse an `rf_repl` or `rf_debug` send in which a keyword argument, after a separator of two or more spaces or a tab, starts with `#` followed by a letter, digit, `_` or `-`, because Robot Framework reads it as the start of a comment. The message SHALL suggest `css=#<id>`, `id=<id>` or `\#`.

#### Scenario: CSS id as a bare argument
- **WHEN** the agent sends `Get Element Count    #make`
- **THEN** the call fails without running, and the message explains the comment rule and suggests `css=#make`

#### Scenario: Comment lines and escaped hashes are allowed
- **WHEN** a send contains a line that starts with `#`, an argument `css=#make`, or an argument `\#make`
- **THEN** the statement is sent unchanged

### Requirement: Session sends choose concise or full output
`rf_repl` and `rf_debug` SHALL accept `output` with the values `concise` (the default) and `full` for `send`, `wait` and `result`. `full` SHALL return the session output as robotcode printed it, subject only to the output cap. `concise` SHALL apply the reductions of the context budget.

#### Scenario: Full output on request
- **WHEN** the agent sends a statement with `output="full"`
- **THEN** the response contains every log line robotcode printed for it, including library INFO messages

### Requirement: rf_repl find searches the session's last snapshot
`rf_repl action="find"` SHALL take a text or regular expression in `statement` and return the lines of the last `Get Aria Snapshot` result of that session that match, case-insensitively, each with up to two lines of context and `...` between gaps, without running anything in the session. When the session has no snapshot yet, the call SHALL fail with a message that says to take one.

#### Scenario: Find a button
- **GIVEN** the last snapshot of the session contains `- button "Add to cart"` among 200 other lines
- **WHEN** the agent calls `rf_repl(action="find", session_id=..., statement="add to cart")`
- **THEN** the response contains that line with its neighbours and not the rest of the snapshot

#### Scenario: No snapshot yet
- **WHEN** `find` is called on a session that has not returned a snapshot
- **THEN** the call fails with a message to send `Get Aria Snapshot` for the section first
