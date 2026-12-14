## ADDED Requirements

### Requirement: Session tools ignore a retired output argument
`rf_repl` and `rf_debug` SHALL NOT publish an `output` parameter. A call that passes `output`, with any value, SHALL run as if it had not been given and SHALL NOT fail validation.

#### Scenario: Agent still sends output
- **WHEN** an agent calls `rf_repl(action="send", session_id=..., statement="Get Url", output="full")`
- **THEN** the statement runs and the response is the same as without `output`

#### Scenario: Published schema
- **WHEN** a client lists the tools
- **THEN** neither the `rf_repl` nor the `rf_debug` input schema has an `output` property

### Requirement: Session responses list saved output files
A `send`, `wait` or `result` response of `rf_repl` or `rf_debug` that saved output to files SHALL list their absolute paths in an `output_files` field, in the order the output appeared. A response that saved no file SHALL NOT have the field.

#### Scenario: Two large values in one send
- **WHEN** a send runs `Get Aria Snapshot    css=body` and `Get Page Source`, and both results are saved
- **THEN** `output_files` lists the `.yml` path and then the `.html` path

#### Scenario: Nothing saved
- **WHEN** a send returns only short output
- **THEN** the response has no `output_files` field

### Requirement: Saved tests never contain rf-mcp's own statements
A test written by `rf_repl action="save"`, or by a `.save` line in a send, SHALL NOT contain the statements rf-mcp ran in the session to save output files. It SHALL contain every other statement it would have contained without them.

#### Scenario: Save after a saved page source
- **GIVEN** a session ran `Get Page Source`, and rf-mcp saved the value with a statement of its own
- **WHEN** the agent calls `rf_repl(action="save", session_id=..., save_path="tests/page.robot")`
- **THEN** `tests/page.robot` contains `Get Page Source` and none of rf-mcp's statements

## REMOVED Requirements

### Requirement: Session sends choose concise or full output
**Reason**: In the `repl-web-exploration` agent experiment, small agents set `output="full"` before they had seen any reduced output (167 of 356 sends), which made REPL output 30% larger instead of 30% smaller. Large output now goes to files that the agent can search.
**Migration**: Search the saved file named in the response (grep or `Select-String`), or use `rf_repl action="find"` when the server is remote. A passed `output` argument is ignored.
