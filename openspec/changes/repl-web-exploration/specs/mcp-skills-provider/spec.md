## ADDED Requirements

### Requirement: Built-in guidance teaches scoped snapshots
The built-in skills, the built-in hints and the `rf_repl` description SHALL teach a `Get Aria Snapshot` scoped to the form, dialog or section the agent works in, using an `id=`, `css=` or `role=` locator. They SHALL present `css=body` only for getting oriented on a newly opened page, and `rf_repl action="find"` for locating one element. They SHALL NOT recommend `css=main` as a general scope.

#### Scenario: Locator skill example
- **WHEN** an agent reads `skill://rf-locators/SKILL.md`
- **THEN** the Browser row shows a scoped snapshot (for example of a form by id) and mentions `find`, and `css=body` appears only as the first look at a new page

#### Scenario: Hints no longer show css=body
- **WHEN** a built-in hint suggests inspecting the page
- **THEN** its example scopes the snapshot to a section instead of `css=body`
