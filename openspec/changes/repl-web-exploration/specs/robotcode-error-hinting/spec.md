## ADDED Requirements

### Requirement: Built-in hint for inputs covered by a styled element
The built-in catalog SHALL contain a rule that matches a Browser action failing because another element "intercepts pointer events". Its hint SHALL say that the input is covered by a styled element. It SHALL suggest clicking its label (`css=label:has(#<id>)` or `text="<label>"`) or `Click With Options    <locator>    force=True`. It SHALL say that a `role=` locator for the same input fails the same way.

#### Scenario: Custom radio button
- **WHEN** a REPL send `Click    css=#gendermale` fails with `<span class="ideal-radio"></span> intercepts pointer events`
- **THEN** the response carries the hint with the label, text and force alternatives

### Requirement: Built-in hint for Browser timeouts while exploring
The built-in catalog SHALL contain a rule that matches a Browser `TimeoutError` with the default 10 s timeout in a REPL session. Its hint SHALL suggest `Set Browser Timeout    3s` while exploring, so that a wrong locator fails fast. It SHALL say to remove that line, or to set the suite's own timeout, before saving the test.

#### Scenario: Timeout in the REPL
- **WHEN** a REPL send fails with `TimeoutError: locator.click: Timeout 10000ms exceeded.`
- **THEN** the response carries the hint to set a short Browser timeout while exploring

#### Scenario: Not in test runs
- **WHEN** an `rf_run` test fails with the same timeout
- **THEN** this exploration hint is not attached
