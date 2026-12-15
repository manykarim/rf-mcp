## ADDED Requirements

### Requirement: agy models run through the agy CLI
A model named `agy-<model>` SHALL run through `agy --model <model> --mode auto --output-format stream-json -p <prompt>` in the seeded project. The MCP servers of the condition SHALL be written to the project's `.agents/mcp_config.json`, and the `mcp+sync` setup SHALL sync skills for the agent `agy`.

#### Scenario: Gemini Hydrogen with rf-mcp
- **WHEN** the harness runs `agy-gemini-4-hydrogen-low` under `mcp+sync`
- **THEN** the project has `.agents/mcp_config.json` with the rf-mcp server and the synced skills before agy starts

### Requirement: agy transcripts map onto the grader call model
The harness SHALL map agy's stream-json steps onto the call model the graders use: MCP calls as `mcp__<server>__<tool>`, shell commands as PowerShell, file reads as Read, and file writes as Write or Edit. Turns SHALL be the number of model responses, and tokens SHALL come from agy's result event.

#### Scenario: Metrics of an agy run
- **WHEN** an agy run ends
- **THEN** the result records turns, input and output tokens, and the rf-mcp calls by tool name, and the process graders run on it as on a Claude transcript

### Requirement: A condition serves rf-mcp from another checkout
A condition `mcp@<label>` SHALL serve the rf-mcp source tree `<dir>`, given as `--rf-mcp <label>=<dir>`, while the project environment and every other setting stay the same. `mcp+sync@<label>` SHALL also sync that tree's skills. Results SHALL be labeled `mcp-<label>` and `mcp-sync-<label>`. This allows comparing two rf-mcp versions in one sweep.

#### Scenario: Before and after
- **WHEN** a sweep runs `--conditions mcp,mcp@main --rf-mcp main=<worktree of main>`
- **THEN** each scenario and model runs once with the working tree's rf-mcp and once with the worktree's rf-mcp, in the same project environment

#### Scenario: Served in the project environment
- **GIVEN** rf-mcp is installed in the project environment
- **WHEN** a run uses `mcp@main`
- **THEN** the server runs with the project's interpreter and `<dir>/src` first on `PYTHONPATH`, so robotcode still sees the project's libraries

#### Scenario: No rf-mcp in the project environment
- **WHEN** a run uses `mcp@main` and rf-mcp is not installed in the project environment
- **THEN** the server runs with `uv run --directory <dir> rf-mcp`

### Requirement: Install guards can cover every condition
With `--guard`, the harness SHALL put its pip and uv guard shims first on the agent's PATH for every condition, not only `cli` and `client`, so that no agent run can change the shared project environment.

#### Scenario: agy tries to install a package
- **WHEN** an agent under `mcp+sync --guard` runs `uv add pypdf`
- **THEN** the guard refuses it, the project environment is unchanged, and the next runs of the sweep are not skipped

### Requirement: Exploratory web scenario on a styled form
The `baseline` suite SHALL include `ux_tricentis`. It asks for a Browser test `tests/web/insurance.robot` that fills the vehicle, insurant and product forms of `https://sampleapp.tricentis.com/101/`, selects the Silver price option and asserts that a price is shown, built step by step. It SHALL be graded by running that suite again independently.

#### Scenario: Grading
- **WHEN** a `ux_tricentis` run ends
- **THEN** the grade records whether the file exists and whether `Tests.Web.Insurance` passes when run again, along with the analyze errors in the file
