## MODIFIED Requirements

### Requirement: Built-in skill covers the upstream robotcode practices
The built-in `rf-robotcode` skill SHALL translate every applicable practice of `robotframework-agent-plugins` `plugins/robotcode/skills/robotcode` (SKILL.md and `references/*.md`) at the plugin release it names (plugin 2.9.0, commit a6198b2) into `rf_*` tool terms, or list it as intentionally not applicable. The practice checklist SHALL name that release and commit. Detailed material SHALL live in `references/` files of the skill, served via `skill://rf-robotcode/{path*}`.

#### Scenario: Practice checklist is covered
- **WHEN** the practice checklist derived from the upstream skill at plugin 2.9.0 is compared against `skill://rf-robotcode/SKILL.md` and its references
- **THEN** every practice is either covered in rf-mcp terms or listed in the skill as intentionally not applicable (for example CLI-only install advice), and a unit test asserts the presence of the key rules

#### Scenario: Checklist names its upstream release
- **WHEN** an agent or maintainer reads `skill://rf-robotcode/references/practices.md`
- **THEN** it names plugin 2.9.0 and commit a6198b2 as its source, so a later upstream release shows which practices are new

#### Scenario: Practice without an rf-mcp tool
- **WHEN** the checklist reaches the upstream practice of comparing several runs with `results compare`
- **THEN** it lists the practice as not available in rf-mcp and names `rf_results action="diff"` on two runs as the way, instead of an `rf_*` call that does not exist

#### Scenario: Variable scopes in the debugger
- **WHEN** an agent stopped in `rf_debug` needs a changed value to reach later tests of the suite
- **THEN** the skill tells it to send `.set --suite ${name} <value>` (or `--test`, `--global`), and that a single variable as the value keeps its type (`.set ${n} ${7}` sets the number 7) while anything else is a string
