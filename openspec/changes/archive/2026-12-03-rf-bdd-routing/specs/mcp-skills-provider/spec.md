## MODIFIED Requirements

### Requirement: Server instructions as an intent routing table
The MCP server `instructions` SHALL contain a compact intent-to-tool routing table mirroring the upstream robotcode skill's "Pick the mode first" section, plus hard rules: never read or grep `output.xml`, select tests by longname from `rf_discover`, run `rf_analyze` before running new or edited suites, and stop sessions or announce open ones. The instructions SHALL stay under 2,500 characters.

#### Scenario: Instructions carry the routing rules
- **WHEN** a client reads the server `instructions` after `initialize`
- **THEN** they contain the routing table and the four hard rules, and are at most 2,500 characters long

#### Scenario: Instructions state the authoring loop and when it is done
- **WHEN** a client reads the server `instructions`
- **THEN** they give one ordered authoring loop (start one `rf_repl` session and reuse it; look keywords up instead of guessing; send several known steps per `send`; after a failure fix and retry once, never repeat the same failing call; write files, `rf_analyze` until clean, `rf_run` by longname until passing) and state that the task is done only when `rf_analyze` is clean and `rf_run` passes, carried over from the legacy `lean` template whose fixed order and finish condition gave zero session churn in a five-run Haiku sweep

#### Scenario: Instructions route project orientation to one multi-file read
- **WHEN** a client reads the server `instructions` in server mode
- **THEN** the routing table sends reading specs, docs, robot.toml, resources and tests to `rf_discover action="read"` with all paths or globs in one call, instead of one `Read` per file
- **AND** the first step of the authoring loop is that one read

#### Scenario: Instructions route UI work to the locator skill
- **WHEN** the `rf-locators` skill is in the catalog and a client reads the server `instructions`
- **THEN** the routing table sends writing or fixing UI steps (Browser, SeleniumLibrary, AppiumLibrary) to reading `skill://rf-locators/SKILL.md` first

#### Scenario: Instructions route specifications to the BDD skill
- **WHEN** a skill named `rf-bdd` is among the skills the server finds at startup (the installed `robotframework-plugins` 5.1.0 or newer, a ref-channel snapshot that has it, a `--skills-dir` folder, or the startup project's own skills) and a client reads the server `instructions`
- **THEN** the routing table sends Gherkin or Given/When/Then given as input to reading `skill://rf-bdd/SKILL.md` first
- **AND** the row does not name acceptance criteria, rules or requirements in general

#### Scenario: No BDD row without the skill
- **WHEN** no skill named `rf-bdd` is found at startup, for example with `robotframework-plugins` 5.0.0 or without the package
- **THEN** the routing table has no row that names `rf-bdd`

### Requirement: Instructions translate official skill commands to rf-mcp tools
When official skills are served, the server `instructions` SHALL state that those skills describe `robotcode` commands, SHALL map each command to its rf-mcp tool, and SHALL name `skill://rf-robotcode/SKILL.md` as the `robotcode` skill those skills refer to. The instructions SHALL stay under 2,500 characters.

#### Scenario: Official skills served
- **WHEN** `robotframework-plugins` is installed and a client reads the server `instructions`
- **THEN** they map `robotcode repl` to `rf_repl`, `robot` to `rf_run`, `discover` to `rf_discover`, `analyze` to `rf_analyze`, `results` to `rf_results`, `doc` and `libdoc` to `rf_doc`, and `debug` to `rf_debug`
- **AND** they name `skill://rf-robotcode/SKILL.md` as the official skills' `robotcode` skill, and are at most 2,500 characters long

#### Scenario: No official skills
- **WHEN** `robotframework-plugins` is not installed
- **THEN** the `instructions` carry no command-to-tool mapping

### Requirement: Official skills take one line in the instructions catalogue
The skill catalogue in the server `instructions` SHALL list project skills, `--skills-dir` skills and built-in skills one row each, in that order after the built-in `rf-robotcode` row, and SHALL summarise the official skills in one line. The catalogue heading, the official skills line and the `rf-robotcode` row SHALL always fit. A skill whose row does not fit SHALL be named in one final row that points to `list_resources`.

#### Scenario: Catalogue with the official package
- **WHEN** `robotframework-plugins` bundling ten skills is installed and a client reads the server `instructions`
- **THEN** the catalogue holds a row for `skill://rf-robotcode/SKILL.md` and one line that starts "Official skills (10, robotframework-plugins)", not a row for each of them and not the words "library skills"
- **AND** that line points to `list_resources` and says that the skills matching the project's libraries come with the first tool result

#### Scenario: Project skills next to the official package
- **WHEN** the server starts in server mode in a project with two project skills, `robotframework-plugins` serves ten skills including `rf-bdd`, and a client reads the server `instructions`
- **THEN** each project skill has a row or is named in the final `list_resources` row, the `rf-robotcode` row is present, and the instructions are at most 2,500 characters long

#### Scenario: Custom hints that fail to load
- **WHEN** custom hint rules fail to load, the server starts outside any project, `robotframework-plugins` serves `rf-bdd`, and a client reads the server `instructions`
- **THEN** they say that custom hints were not loaded and point to `rf-mcp doctor` for the details, keep the catalogue heading, the official skills line and the `rf-robotcode` row, and are at most 2,500 characters long
