## MODIFIED Requirements

### Requirement: Serve layered skills over MCP resources and tool bridge
The system SHALL expose `SKILL.md` directories over MCP through FastMCP's non-deprecated skills API (`skill://{name}/SKILL.md`, `skill://{name}/_manifest` and `skill://{name}/<file path>`), inject a compact skill catalog signpost into the MCP server `instructions`, and enable `ResourcesAsTools` (`list_resources` / `read_resource`) so both resource-capable and tools-only coding agents can read skills.

#### Scenario: Tools-only coding agent reads skill over MCP
- **WHEN** a coding agent connects to `rf-mcp` and invokes `read_resource` with `uri="skill://rf-robotcode/SKILL.md"`
- **THEN** `rf-mcp` returns the full `SKILL.md` content for the `rf-robotcode` skill

#### Scenario: Server starts without deprecation warnings
- **WHEN** `rf-mcp` starts with FastMCP 4.2 or later
- **THEN** no `FastMCPDeprecationWarning` about a skills provider is emitted

## ADDED Requirements

### Requirement: Skill listing stays compact
`list_resources` SHALL list only each served skill's `SKILL.md` and `_manifest`. Every other file of a served skill SHALL stay readable by its URI, and the skill's `_manifest` SHALL name it.

#### Scenario: Listing names each skill twice, not every file
- **WHEN** the official package serves `rf-bdd`, whose folder holds references and example projects, and a client calls `list_resources`
- **THEN** the result holds `skill://rf-bdd/SKILL.md` and `skill://rf-bdd/_manifest` and no other `skill://rf-bdd/` entry

#### Scenario: A supporting file is read by its URI
- **WHEN** a client reads `skill://rf-bdd/_manifest` and then `read_resource` with the URI of a file it names, for example a file under `references/`
- **THEN** `rf-mcp` returns that file's content

### Requirement: Invalid skill folders are skipped
A skill folder that is not a valid Agent Skill SHALL NOT be served, and SHALL NOT stop any other skill from being served. A folder is invalid when its `SKILL.md` frontmatter is not valid YAML or has no `description`, when its frontmatter `name` differs from the folder name, or when it breaks the file rules of the skills API (symlinks, file count, total size). When a skill name is invalid in one layer, the same name from the next layer SHALL be served.

#### Scenario: One invalid project skill
- **WHEN** a project's skill folder `team_conventions` has a `SKILL.md` named `team-conventions`, next to a valid project skill, and a client calls `list_resources`
- **THEN** the valid project skill, the official skills and the built-in skills are listed, `team_conventions` is not, and reading `skill://rf-robotcode/SKILL.md` succeeds

#### Scenario: An invalid override falls back to the next layer
- **WHEN** a project's `rf-bdd` skill folder has no `description` in its frontmatter and the official package serves `rf-bdd`
- **THEN** `skill://rf-bdd/SKILL.md` returns the official skill

### Requirement: Invalid skill folders are reported
The server SHALL log one warning per invalid skill folder. `rf-mcp doctor` SHALL list each invalid folder with the reason. The skill catalogue in the server `instructions` and the library skill pointers SHALL name only skills that are served.

#### Scenario: Doctor names the invalid folder
- **WHEN** a user runs `rf-mcp doctor` in a project whose skill folder `team_conventions` has a `SKILL.md` named `team-conventions`
- **THEN** it lists the `team_conventions` folder and says that the folder name must match the `SKILL.md` name

#### Scenario: The catalogue leaves the invalid skill out
- **WHEN** the server starts in a project whose only project skill is invalid
- **THEN** the skill catalogue in the server `instructions` has no row and no `more skills` entry for it
