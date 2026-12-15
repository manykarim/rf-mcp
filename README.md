# rf-mcp — Robot Framework Agentic Engineering MCP Server

> [!IMPORTANT]
> **rf-mcp is being heavily refactored.** Version 2.0 rebuilds it on the RobotCode CLI, and this README already
> describes that new implementation. See the [2.0 release notes](docs/RELEASE_NOTES_v2.0.0.md) for what changed.
>
> 2.0 is not on PyPI yet, so `pip install rf-mcp` and `uv add rf-mcp` still install **0.36.x**. To try 2.0 now,
> install it from GitHub:
>
> ```bash
> uv add --dev "rf-mcp @ git+https://github.com/manykarim/rf-mcp" "robotcode[all]>=2.9.0"
> ```
>
> **Using rf-mcp 0.36.x or earlier?** Install it as a tool and register it with your coding agents:
>
> ```bash
> uv tool install "rf-mcp[all]==0.36.*"
> robotmcp install          # or: claude mcp add rf-mcp -- uvx "rf-mcp[all]==0.36.*"
> ```
>
> The full 0.36 documentation is at the [`v0.36.0` tag](https://github.com/manykarim/rf-mcp/tree/v0.36.0).

`rf-mcp` is a lean, customizable Model Context Protocol (MCP) server built on **[RobotCode](https://robotcode.io/) (`>=2.9.0`) CLI**, **`robotcode session`**, and **FastMCP Skills over MCP (SEP-2640)**.

It empowers coding agents (**Claude Code**, **OpenAI Codex**, **Google Antigravity (`agy`)**, **GitHub Copilot**, **OpenCode**) to discover, analyze, document, author (`repl`), debug (`robot-debug`), execute, and maintain Robot Framework tests and tasks across local machines, remote test runners, zero-daemon remote MCP setups, and CI pipelines.

---

## Key Capabilities

1. **8 Focused `robotcode`-Powered MCP Tools**:
   - `rf_discover`: Project suite, test, task, tag, file, test metadata (`--values`), profile (`profiles show` for a profile's effective settings), and merged `robot.toml` discovery (`robotcode -f json discover|config|profiles`), with `--search` and a compact `longname` / `source:line` / `tags` projection (`verbose=true` for full items).
   - `rf_analyze`: Millisecond headless LSP semantic static analysis (`robotcode -r <root> -f json analyze code`).
   - `rf_doc`: Project-aware library, `.resource`, and keyword documentation (`robotcode -f json doc {lib|keywords|keyword}`).
   - `rf_run`: Scoped test/task execution (`robotcode robot`, supporting `-bl <longname>`, `-btm <metadata>`, `--rpa`, `-p <profile>`, `--wrapper`, and inline file synchronization for remote test runners).
   - `rf_results`: Server-side querying, diffing and merging of `output.xml` / `output.json` (`robotcode -f json results {summary|show|log|stats|diff}` with `--search`, `--sort`, `--level`, `--max-depth`, `--by`, `--extract` screenshot extraction, and `rebot --merge`). Result files are chosen only with `output_path`.
   - `rf_repl`: Stateful multi-turn interactive exploration and test authoring (`start`, `send`, `wait`, `status`, `result`, `interrupt`, `list`, `save`, `stop`) backed by `robotcode -f json session` (`session start repl`, `.save -t "Name" file.robot`, and native `Browser.Get Aria Snapshot`); edited libraries load after `stop` and a new `start`.
   - `rf_debug`: Stateful multi-turn live test debugger (`start`, `send`, `wait`, `status`, `result`, `interrupt`, `list`, `stop`) backed by `robotcode -f json session` (`session start debug`, pausing on uncaught failures or `--break file.robot:line`, preserving `output.xml` via `--output NONE --log NONE --report NONE`, and inspecting `.where`, `.vars --user`, `.list`).
   - `rf_diagnose`: Ranked, library-aware error recovery hinting (Browser, Selenium, Appium, Requests, PlatynUI, BuiltIn, REPL syntax) extensible via `<workspace>/.robotframework/hints.toml`.

2. **3 Execution Topologies (`server`, `client`, and CI) — Zero Extra Client Daemons**:
   - **Mode 1: Full Local (`--mode server`, `stdio` or `http`)**: `rf-mcp` runs locally alongside your project and executes `robotcode` and `robotcode session` directly.
   - **Mode 2: Remote Test Runner (`--mode server --transport http`)**: `rf-mcp` and `robotcode` run on a remote test container/VM (with browsers/devices/displays), accepting inline `files` synchronization from the coding agent.
   - **Mode 3: Zero-Daemon Remote MCP + Local `robotcode` (`--mode client --transport http`)**: `rf-mcp` runs remotely while the coding agent and `robotcode` run on the developer's machine. `rf-mcp` serves project/ecosystem skills over MCP, synthesizes shell-safe local `robotcode` & `robotcode session` commands for PowerShell and Bash, and diagnoses failures via `rf_diagnose`. The agent's `root` is passed to `robotcode -r` verbatim (it is a path on the client machine); without one, `-r` is omitted. `rf_debug start` also returns a one-shot `fallback_command` for agent shells that kill background processes; `rf_repl` has none, because a one-shot REPL cannot replay earlier turns.

   Client-mode commands are executed by a test in both supported shells: **PowerShell 7+** and **bash**. Windows PowerShell 5.1 is untested (its quoting of native arguments differs). Commands set `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8` and `ROBOTCODE_FORCE_AI_AGENT=1`.

3. **Skills over MCP (SEP-2640 + `ResourcesAsTools`) & Plugin Coexistence**:
   - Serves layered `SKILL.md` directories over MCP (`skill://{name}/SKILL.md` + `list_resources` / `read_resource` tools for tool-only agents):
     1. Project-local `<workspace>/.robotframework/skills/`
     2. External plugin directories via `--skills-dir` / `RF_MCP_SKILLS_DIR`, for example a clone or company mirror of [`MarketSquare/robotframework-plugins`](https://github.com/MarketSquare/robotframework-plugins)
     3. The official Robot Framework skills from [`robotframework-plugins`](https://pypi.org/project/robotframework-plugins/), installed with rf-mcp
     4. Built-in skills: `rf-robotcode` (tool routing, triage, debugging, REPL authoring, results, analysis, configuration; maps the upstream robotcode practices P1-P46), `rf-locators` (Browser, SeleniumLibrary, AppiumLibrary and PlatynUI locators, shadow DOM and iframes, keyword per intent, library chooser) and `rf-requests` (RequestsLibrary for REST, SOAP/XML and GraphQL). Detail lives in `references/` files, e.g. `skill://rf-robotcode/references/triage.md`.
   - The server `instructions` are a short intent routing table plus the authoring loop and its finish condition (done only when `rf_analyze` is clean and `rf_run` passes). When `rf-bdd` is served, a row sends Gherkin or Given/When/Then given as input to `skill://rf-bdd/SKILL.md` first. The skill catalogue keeps every name: skills whose row does not fit within the 2,500-character budget are listed in a final `more skills` row that points to `list_resources`.

4. **OpenTelemetry Observability**:
   - Built-in child spans (`rf_mcp.discover`, `rf_mcp.analyze`, `rf_mcp.doc`, `rf_mcp.run`, `rf_mcp.results`, `rf_mcp.repl`, `rf_mcp.debug`, `rf_mcp.diagnose`) nested under FastMCP server spans, plus metrics (`rf_mcp.commands.total`, `rf_mcp.command.duration_ms`, `rf_mcp.hints.generated`, `rf_mcp.skills.read`, `rf_mcp.skills.pointed`).

---

## Installation & Quick Start

rf-mcp needs Python 3.11+ and [uv](https://docs.astral.sh/uv/) 0.12 or newer (`uv self update`). It runs
`robotcode[all]>=2.9.0` in your project's own environment, so it sees the libraries and `robot.toml` your tests
use.

rf-mcp installs the official Robot Framework skills with it: the
[`robotframework-plugins`](https://github.com/MarketSquare/robotframework-plugins) package (5.0.0 or newer). Its
general `rf-core` skills (the Robot Framework language, Python keyword libraries, project setup and, from 5.1.0,
Gherkin/BDD with `rf-bdd`) and its library skills for Browser, SeleniumLibrary, RequestsLibrary, AppiumLibrary and
PlatynUI are served over MCP. The library skills that match your project's libraries are attached to the agent's
first tool result.
To get newer skills without a new rf-mcp release, run `uv tool upgrade rf-mcp`. To pin them, run
`uv tool install rf-mcp --with robotframework-plugins==<version>`. To follow the repository between releases, set a
channel such as `stable` with `rf-mcp init --official-skills stable` and fetch it with
`rf-mcp update-skills --ref stable` (`RF_MCP_OFFICIAL_SKILLS`; see
[Newer official skills](docs/CONFIGURATION.md#newer-official-skills)).

### Option A: one install for all projects (recommended)

```bash
uv tool install rf-mcp
rf-mcp init --scope user --agent all --write   # registers `rf-mcp` with each installed agent, for every project
```

Open any Robot Framework project in your agent and the tools work there: rf-mcp finds the project root from the
folder the agent starts it in and runs robotcode with the project's `.venv`. A project needs only Robot Framework
and its libraries; when its environment has no robotcode (or an older one), rf-mcp adds its own robotcode version
through uv without changing the project. See
[Which Python runs your tests](docs/CONFIGURATION.md#which-python-runs-your-tests).

### Option B: install into the project

```bash
uv add --dev rf-mcp "robotcode[all]>=2.9.0"
rf-mcp init --agent all --write                 # writes .mcp.json, .codex/config.toml, .vscode/mcp.json, ...
```

The project files `init` writes start `uv run rf-mcp` and contain no paths, so they can be committed and work in
every clone. With pip: `pip install rf-mcp "robotcode[all]>=2.9.0"`.

### Check and customize

```bash
rf-mcp doctor                                   # which root and environment a project gets, robotcode, skills, hints
rf-mcp init --agent claude --url http://mcp.internal:8000/mcp --token-env RF_MCP_TOKEN --write   # connect to a remote server instead
rf-mcp sync-skills --agent claude               # copy the skills into .claude/skills (or .agents/skills)
```

`init` without `--write` prints what it would change. It replaces only its own `rf-mcp` entry in existing files;
a file with comments (common in VS Code) is left alone and the entry is printed to paste. With `--scope user` it
uses each agent's own command (`claude mcp add --scope user`, `codex mcp add`, `copilot mcp add`, `code --add-mcp`,
`agy mcp add`, `opencode mcp add --global`). `sync-skills` leaves an existing skill folder alone when its content differs (exit code 1, listed
under `skipped`); pass `--force` to overwrite it.

---

## Running `rf-mcp`

```bash
# Mode 1: Local stdio MCP server (default); the agent starts it in the project
rf-mcp                                          # optional: -r /path/to/project pins the root, -p ci a profile

# Mode 2: Remote Test Runner over Streamable HTTP (needs authentication on a non-loopback address)
RF_MCP_TOKEN=... rf-mcp --mode server --transport http --host 0.0.0.0 --port 8000 -r /workspace

# Mode 3: Zero-Daemon Remote MCP Server (synthesizes client-side robotcode commands); one token per developer
rf-mcp --mode client --transport http --host 0.0.0.0 --port 8000 --tokens-file /etc/rf-mcp/tokens \
  --skills-dir /opt/robotframework-plugins   # optional: a clone of MarketSquare/robotframework-plugins
```

An HTTP server checks the `Host` and `Origin` headers, keeps calls inside its project root, and takes a shared token,
personal tokens or JWTs from the company identity provider. See
[Security of HTTP servers](docs/CONFIGURATION.md#security-of-http-servers).

### Docker

The images run Mode 2 with Browser, SeleniumLibrary and RequestsLibrary installed; `rf-mcp-vnc` adds a display you can watch in the browser. Mount the project at `/workspace`:

```bash
docker run --rm --shm-size=1g -p 8000:8000 -e RF_MCP_TOKEN -v "$PWD:/workspace" ghcr.io/manykarim/rf-mcp
rf-mcp init --agent claude --url http://localhost:8000/mcp --token-env RF_MCP_TOKEN --write
```

See [docs/DOCKER.md](docs/DOCKER.md) for the VNC image and for building with other libraries.

---

## Project Customization (Zero Code Required)

### 1. Project Skills (`<workspace>/.robotframework/skills/`)
Create `<workspace>/.robotframework/skills/<skill-name>/SKILL.md` to teach connected agents your project's custom libraries, page object patterns, and naming rules. `rf-mcp` automatically discovers and hot-reloads it at `skill://<skill-name>/SKILL.md`.

The folder must be a valid [Agent Skill](https://agentskills.io/specification). Its `SKILL.md` frontmatter is YAML with a `description` and a `name` equal to the folder name, so quote a description that contains `: `. An invalid folder is not served; the other skills still are, and a skill of the same name from the next layer takes its place. `rf-mcp doctor` lists invalid folders and why. `list_resources` names each skill's `SKILL.md` and `_manifest`; the manifest names the skill's other files, which read by their URI.

### 2. Custom Error Recovery Hints (`<workspace>/.robotframework/hints.toml`)
Define project-specific error recovery hints in `.robotframework/hints.toml`:

```toml
[[hints]]
id = "corp-sso-expired"
title = "Corporate SSO token expired"
error_pattern = "401 Unauthorized.*SSO"
keyword_pattern = ".*"
message = "Refresh the session token using the Auth resource before calling the endpoint."
fix_examples = [
    "Import Resource    resources/auth.resource",
    "Refresh SSO Token",
]
relevance = 99
applies_to = ["runtime", "static"]  # default; "static" = rf_analyze diagnostics
```

A file that does not parse, or a rule with an invalid regular expression, is skipped with a warning naming the file, line and rule id; the valid rules and all built-in rules stay active. `rf-mcp doctor` and the server instructions report the skipped entries.

### 3. OpenTelemetry Export
Install `rf-mcp[otel]` and pass `--otel-endpoint http://localhost:4318` (or set `OTEL_EXPORTER_OTLP_ENDPOINT`) to export traces and metrics over OTLP.

---

## Running the full test suite

`uv sync --group dev` and `uv run pytest` run the unit and end-to-end tests. Tests that need more than the dev environment are skipped, and each skip names what enables it.

**Integration tests** (marker `integration`) need libraries rf-mcp does not depend on:
- every snippet of the built-in `rf-locators` shadow DOM / iframe reference and of `rf-requests` runs in `tests/test_cookbook.py` (suites in `tests/cookbook/`), against a widget page with open, nested and closed shadow roots and same-origin, nested, cross-origin and shadow-hosted iframes (`tests/fixtures/web/`), and against a strict REST/SOAP/GraphQL "ledger" API (`tests/fixtures/ledger/`);
- two REPL tests drive a real Browser and SeleniumLibrary environment (`tests/test_output_files.py`, `tests/test_import_on_miss.py`).

One script creates their environment in `.test-envs/` (git-ignored) and prints the variables to set, for bash and PowerShell. It needs Node.js for `rfbrowser init`:

```bash
uv run python scripts/setup_test_envs.py          # add --with-deps on Linux for Chromium's system packages
# set the printed variables, then:
uv run pytest -m integration --fail-on-skip -rs
```

`--fail-on-skip` fails the run when any test is skipped and lists each with its reason. CI's `integration` job runs the tests this way.

| Variable | Enables |
| --- | --- |
| `RF_MCP_COOKBOOK_PYTHON` | Cookbook suites: a Python with robotframework, robotframework-requests, robotframework-browser (after `rfbrowser init`) and robotframework-seleniumlibrary (with Chrome). Default: the interpreter running pytest. |
| `RF_MCP_FIXTURE_PYTHON` | The ledger API fixture: a Python with fastapi, uvicorn, python-multipart and strawberry-graphql. Default: the interpreter running pytest. |
| `RF_MCP_WEB_PYTHON` | The Browser REPL tests: a Python with Browser and SeleniumLibrary and robotcode 2.9.0 or newer. Default: `RF_MCP_COOKBOOK_PYTHON`. |
| `PLAYWRIGHT_BROWSERS_PATH` | Where `rfbrowser init` put the Playwright browsers, when not inside the Browser package. Without it, Browser tests skip with `Executable doesn't exist`. |
| `RF_MCP_LIVE_FETCH=1` | `tests/test_official_package.py -k live`: `rf-mcp update-skills` downloads `stable` and `main` from GitHub. Set `GITHUB_TOKEN` against rate limits. CI runs it weekly. |

Platform skips remain:
- the cmd.exe, cp1252 and drive-letter checks run only on Windows;
- the container round trip needs Docker with Linux containers (Ubuntu CI or WSL; not macOS or Windows runners);
- the symlink check on Windows needs Developer Mode or an administrator shell.

---

## Documentation

- [Getting started](docs/GETTING_STARTED.md): install, connect an agent, a first session, troubleshooting
- [Configuration](docs/CONFIGURATION.md): options, environment variables, execution modes, skills, hints, OpenTelemetry
- [MCP tool reference](docs/MCP_TOOLS.md): every tool and parameter, generated from the published schemas
- [Examples](docs/EXAMPLES.md): tool sequences for triage, authoring, debugging, reruns, remote runners and client mode
- [Docker images](docs/DOCKER.md): headless and VNC test-runner images
- [Release notes 2.0.0](docs/RELEASE_NOTES_v2.0.0.md): what changed from 0.x, with a tool migration table
- [Agent evaluation harness](tests/e2e/agent_eval/README.md): how rf-mcp is measured with real agents and models

Documentation for rf-mcp 0.36 and earlier is at the [`v0.36.0` tag](https://github.com/manykarim/rf-mcp/tree/v0.36.0).
