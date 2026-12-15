## ADDED Requirements

### Requirement: Concise session output drops routine library INFO lines
In concise output, the system SHALL drop from passed parts of a REPL or debug send the `[ INFO ]` lines that match a list of routine library messages (such as Browser's "Clicks the element", "Fills the text", "Successfully created browser" and its launch options). It SHALL keep every other line, including warnings, errors, failures, variable assignments, `Log` messages and snapshots.

#### Scenario: Click chatter is removed
- **WHEN** a passed send runs `Click    css=#login` and robotcode prints `[ INFO ] Clicks the element 'css=#login'.`
- **THEN** the concise response does not contain that line

#### Scenario: Failures keep their log
- **WHEN** a part fails
- **THEN** all its output lines are returned, including INFO lines

#### Scenario: Log output stays
- **WHEN** a passed send runs `Log    ${total}` and robotcode prints `[ INFO ] 42.00`
- **THEN** the concise response contains that line

### Requirement: Concise session output drops an echo that repeats a logged value
In concise output, the system SHALL drop the `=> <value>` echo of a statement when the same send already printed that value, or the beginning of it, in a log line, such as the snapshot that `Get Aria Snapshot` logs.

#### Scenario: Snapshot is shown once
- **WHEN** a send runs `Get Aria Snapshot    css=form`
- **THEN** the concise response contains the snapshot from the log line and no `=> '- ...'` echo of it

### Requirement: Large snapshots are reduced in concise output
In concise output, a `Get Aria Snapshot` result longer than 1,500 characters SHALL be reduced to its interactive, landmark and heading lines (buttons, links, form controls, options, tabs, dialogs, forms, headings, iframes and their names). A note SHALL give the number of hidden lines and say how to see them: `rf_repl action="find"` or `output="full"`. Results up to 1,500 characters SHALL be returned unchanged.

#### Scenario: Big form snapshot
- **WHEN** a send returns a 3,300-character snapshot with 40 form controls and many text lines
- **THEN** the concise response keeps all 40 control lines, hides the text lines, and notes how many lines were hidden and how to find them

#### Scenario: Small snapshot
- **WHEN** a send returns a 300-character snapshot
- **THEN** the concise response contains it unchanged

### Requirement: Session tools accept common names for their statement argument
`rf_repl` SHALL accept `code` and `input` as aliases of `statement`, `rf_debug` SHALL accept `statement` and `code` as aliases of `command`, and `rf_doc` SHALL accept `patterns` as an alias of `pattern`, each only when the published name is not given. The published schemas SHALL stay unchanged.

#### Scenario: code instead of statement
- **WHEN** an agent calls `rf_repl(action="send", session_id=..., code="Log    hi")`
- **THEN** the call runs as if `statement="Log    hi"` was given

#### Scenario: Published name wins
- **WHEN** both `statement` and `code` are given
- **THEN** `statement` is used and `code` is rejected as an unknown argument
