# Configuration

rf-mcp reads command-line options first, then environment variables, then the defaults below. Project settings
(paths, libraries, profiles) stay in the project's `robot.toml`: rf-mcp passes them on to robotcode and does not
duplicate them.

## Command-line options and environment variables

| option | environment variable | default | meaning |
| --- | --- | --- | --- |
| `--mode {server,client,auto}` | `RF_MCP_MODE` | `auto` | Where robotcode runs; see [Execution modes](#execution-modes). |
| `-r`, `--root` | `RF_MCP_ROOT` | not pinned | Pins the project root (the folder with `robot.toml`) for every call that passes no `root`; see [How the project root is found](#how-the-project-root-is-found). |
| `-p`, `--profile` | `RF_MCP_PROFILE` | none | Default `robot.toml` profile (`-p`). |
| `--skills-dir` (repeatable) | `RF_MCP_SKILLS_DIR` (`;` or the OS path separator) | none | Extra skill folders; see [Skills](#skills). |
| `--official-skills` | `RF_MCP_OFFICIAL_SKILLS` | `bundled` | Where the official skills come from: `bundled` (the installed `robotframework-plugins`) or a branch, tag or commit of MarketSquare/robotframework-plugins; see [Newer official skills](#newer-official-skills). |
| | `RF_MCP_OFFICIAL_SKILLS_REFRESH` | `24` | Hours between background fetches of a branch or tag channel; `0` turns them off. |
| `--hints-file` | `RF_MCP_HINTS_FILE` | `<root>/.robotframework/hints.toml` | Custom recovery hints; see [Hints](#hints). |
| `--shell {powershell,bash}` | `RF_MCP_SHELL` | PowerShell on Windows, bash elsewhere | Syntax of client-mode commands. |
| `--transport {stdio,http,sse}` | `RF_MCP_TRANSPORT` | `stdio` | MCP transport. `http` is streamable HTTP at `/mcp`. |
| `--host` | `RF_MCP_HOST` | `127.0.0.1` | Bind address for `http` and `sse`. |
| `--port` | `RF_MCP_PORT` | `8000` | Port for `http` and `sse`. |
| `--idle-timeout` | `RF_MCP_IDLE_TIMEOUT` | `15` | Minutes after which an unused `rf_repl` / `rf_debug` session ends itself. |
| `--timeout` | `RF_MCP_TIMEOUT` | `60` | Seconds a session call waits before it returns `status: running` (poll with `action='wait'`). |
| `--output-files {auto,on,off}` | `RF_MCP_OUTPUT_FILES` | `auto` | Save `rf_repl` / `rf_debug` output over 1,500 characters to `<output folder>/rf-mcp/<session>/` and return the path in `output_files`. `auto` is on for stdio only, where the agent runs on the server's machine. HTTP/SSE servers write no files unless set to `on`, even on a loopback address: a proxy may serve other machines, and saved output can hold secrets. Use `on` only when the agent reads the project through a shared folder. A stopped session's files are removed; those of sessions that ended otherwise when a session starts or stops, and at server start. |
| `--otel-endpoint` | `RF_MCP_OTEL_ENDPOINT`, `OTEL_EXPORTER_OTLP_ENDPOINT` | none | OTLP collector URL; see [OpenTelemetry](#opentelemetry). |
| `--otel-service-name` | `OTEL_SERVICE_NAME` | `rf-mcp` | `service.name` of exported telemetry. |
| `--token-file` | `RF_MCP_TOKEN` (the token itself), `RF_MCP_TOKEN_FILE` | none | Shared bearer token for `http` and `sse`; the file wins over `RF_MCP_TOKEN`. See [Security of HTTP servers](#security-of-http-servers). |
| `--tokens-file` | `RF_MCP_TOKENS_FILE` | none | Personal tokens, one `<identity> <token>` or `<identity> sha256:<hex>` line per developer. |
| `--jwt-jwks-uri`, `--jwt-public-key` | `RF_MCP_JWT_JWKS_URI`, `RF_MCP_JWT_PUBLIC_KEY` | none | Check JWTs from the company identity provider with its JWKS or a PEM public key. |
| `--jwt-issuer`, `--jwt-audience` | `RF_MCP_JWT_ISSUER`, `RF_MCP_JWT_AUDIENCE` | none | Required issuer and audience of those JWTs. |
| `--jwt-required-scope` (repeatable) | `RF_MCP_JWT_REQUIRED_SCOPES` (comma-separated) | none | Scopes every JWT must carry. |
| `--identity-claim` | `RF_MCP_IDENTITY_CLAIM` | `sub` | JWT claim used as the caller identity, for example `preferred_username` or `email`. |
| `--allow-unauthenticated` | `RF_MCP_ALLOW_UNAUTHENTICATED` | off | Let a server that runs robotcode listen on a non-loopback address without authentication (behind a proxy that authenticates). |
| `--allowed-host` (repeatable) | `RF_MCP_ALLOWED_HOSTS` (comma-separated) | loopback names and the bind address | Extra `Host` header values to accept, such as a service name; `*` turns the check off. |
| `--allowed-origin` (repeatable) | `RF_MCP_ALLOWED_ORIGINS` (comma-separated) | same origin and loopback | Extra browser origins to accept. |
| | `RF_MCP_SKILL_POINTERS` | `1` | `0` turns off `project_skills` and the skill links on hints; see [Skills for the project's libraries](#skills-for-the-projects-libraries). For troubleshooting and comparisons. |
| `-V`, `--version` | | | Print the version. |

The subcommands `rf-mcp doctor`, `rf-mcp init` and `rf-mcp sync-skills` are described in
[GETTING_STARTED.md](GETTING_STARTED.md), `rf-mcp update-skills` in [Newer official skills](#newer-official-skills). `python -m robotmcp` is the same as `rf-mcp`.

The server sets `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8` and `ROBOTCODE_FORCE_AI_AGENT=1` for every robotcode
process, and client-mode commands set them too.

## Execution modes

| mode | where robotcode runs | typical setup |
| --- | --- | --- |
| `server` | on the MCP host, started by rf-mcp | Local stdio server in the project environment, or a remote test runner over HTTP |
| `client` | in the agent's own shell | A shared HTTP server that serves skills and hints; tests run on the developer's machine |
| `auto` | `server` when `robotcode` is on the PATH or installed next to rf-mcp, else `client` | Default |

Every tool takes `target='server'` or `target='client'` to override the mode for one call.

### Local (server mode, stdio)

```bash
rf-mcp
```

Started by the agent in the project, rf-mcp finds the project itself (see
[How the project root is found](#how-the-project-root-is-found)). `-r <path>` pins the root and `-p ci` sets a default
profile, for example `rf-mcp -r /path/to/project -p ci`. This is what `rf-mcp init` configures.

### Remote test runner (server mode, HTTP)

```bash
RF_MCP_TOKEN=... rf-mcp --mode server --transport http --host 0.0.0.0 --port 8000 -r /workspace
```

rf-mcp runs next to the browsers, devices or displays, for example in the [Docker image](DOCKER.md). The agent
edits files locally and sends them with the `files` argument (`{"tests/login.robot": "<content>"}`); the server
writes them below the root before the call. Paths are relative to the root, and absolute paths or `..` are refused.
One call synchronizes at most 200 files and 5 MB of text.

A runner on a non-loopback address needs authentication; see [Security of HTTP servers](#security-of-http-servers).

### Client mode

```bash
rf-mcp --mode client --transport http --host 0.0.0.0 --port 8000 --tokens-file /etc/rf-mcp/tokens \
  --skills-dir /opt/team-skills
```

This is the setup for a central server: one rf-mcp for every developer's agent, each with a personal token (or a JWT),
while the tests run where each developer runs them.

Tools return a `command` for the agent's shell instead of running it. A server started with `--mode client` never
runs robotcode: a call with `target='server'` fails with an error. The agent's `root` is passed to `robotcode -r`
as given, because it is a path on the client machine; without one, `-r` is left out. `rf_debug start` also returns
a `fallback_command` for agent shells that end background processes. `rf_repl` has none, because a one-shot REPL
cannot replay earlier turns. After a local run, the agent reports the output with `rf_report` (see below).

Client-mode commands are tested in PowerShell 7+ and bash. Windows PowerShell 5.1 is not tested; its quoting of
native arguments differs.

### Central server

One rf-mcp in client mode serves every developer's agent, and never runs Robot Framework itself. Each developer keeps
`robotcode[all]` (2.9.0 or newer) in the project's own environment; nothing else is installed on their machine.

- **Deployment:** `--mode client` with authentication, so each call carries the developer's identity: `--tokens-file`
  for personal tokens or the JWT options for single sign-on (see [Security of HTTP servers](#security-of-http-servers)).
  Team skills (`--skills-dir`) and team hints (`--hints-file`) apply to every developer.
- **Workflow the responses ask for:**
  1. The agent runs the returned `shell_command` in its own shell with the project's robotcode (on `PATH`,
     `.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe` or `uv run robotcode`). Responses forbid installing or
     upgrading packages.
  2. After an `rf_run` command, and after a failed `rf_repl` or `rf_debug` send, the agent calls `rf_report` with the
     exit code and output. The server answers as server mode would: the outcome line, the failed tests, hints from the
     built-in rules and `--hints-file`, and after the third failing run of the same test the pointer to `rf_debug`.
     Failure streaks are counted per developer and project.
  3. The agent stops the REPL and debug sessions it started.
- **Containers:** with `container="<name>"` (or `podman:<name>`, `wsl-docker:<name>`), commands run through `exec` in
  a container that is already running, in `--container-root` (default `/work`); see
  [Running in a local container](DOCKER.md#running-in-a-local-container).
- **Reported results are the agent's report.** The server parses the output it is given and cannot prove that a run
  happened; responses mark them `reported_by_client`. In the 2026-12-12 experiments every reported result matched the
  run's `output.xml`.

What the agents did with a central client-mode server in those experiments (Windows, robotcode only in each project's
`.venv`):

| agent | runs and `rf_report` | REPL and debug sessions |
| --- | --- | --- |
| Claude Code, OpenCode, Copilot CLI | yes | live sessions |
| Codex | yes (its sandbox needs a PowerShell it can start) | one-shot debug fallback in its sandbox: the sandbox blocks robotcode's session folder and named pipes; live sessions without the sandbox |
| Antigravity | yes | one-shot debug fallback: its terminal ends background processes after each command |

## Security of HTTP servers

stdio needs none of this: the agent starts rf-mcp itself. On `http` and `sse`, rf-mcp checks every request.

- **Host and Origin.** A request whose `Host` header is not a loopback name, the bind address or an
  `--allowed-host` gets HTTP 421; a browser request from a foreign `Origin` gets 403. This stops DNS rebinding and
  cross-site requests. A container reached as `localhost:8000` through a port mapping works as it is; one reached by
  its service name needs `--allowed-host <name>`. Behind a proxy that rewrites `Host`, use `--allowed-host '*'`.
- **Authentication.** With a method configured, every request must send `Authorization: Bearer <token>`; anything
  else gets 401 and no tool runs. Each method gives the caller an identity, recorded in OpenTelemetry spans as
  `enduser.id`.

| method | options | identity | for |
| --- | --- | --- | --- |
| shared token | `RF_MCP_TOKEN` or `--token-file` | `shared` | one user or one pipeline |
| tokens file | `--tokens-file` | the line's name | a central server without single sign-on |
| JWT | `--jwt-jwks-uri` (or `--jwt-public-key`), `--jwt-issuer`, `--jwt-audience` | the `--identity-claim` value | single sign-on with the company identity provider |

  Methods can be combined; a token is accepted when one of them accepts it.

- **Start-up refusal.** A server that can run robotcode (`--mode server` or `auto`) refuses to listen on a
  non-loopback address without authentication. `--allow-unauthenticated` overrides this for setups where a proxy
  authenticates; rf-mcp then logs that anyone who can reach the port can run code on the host. A `--mode client`
  server only returns commands, so it starts without authentication, and logs that all callers share the identity
  `anonymous`.
- **The project root is a boundary.** In server mode on HTTP, a call's `root` must be the startup root (`--root`,
  or the root found from the working directory) or a folder inside it, and so must the path arguments the server
  uses: `paths`, `files`, `outputdir`, `output`, `rerunfailed`, `output_path`, `baseline`, `merge_inputs`,
  `extract_dir`, `save_path`, `source`, `variable_files`, file breakpoints and a library given as a file. A path
  outside fails with an error naming the argument. MCP roots outside the startup root are ignored.
- **A `.robot` file can run any code.** Python in a `.robot` file, a library, a listener or a variable file runs on the
  server. The root boundary keeps confused agents inside the project; authentication is what keeps strangers out.
  On a server-mode runner, all authenticated clients can still see and stop each other's sessions.

### Tokens file

```text
# rf-mcp tokens: <identity> <token> or <identity> sha256:<hex of the token>
alice  sha256:6b86b273ff34fce19d6b804eff5a3f5747ada4eaa22f1d49c01e52ddb7875b4b
bob    sha256:d4735e3a265e16eee03f59718b9b5d03019c07d8b6c51f64fa110485587aa5ef
```

Identities are letters, digits and `. _ @ + -`, each used once; `shared` and `anonymous` are reserved. A hash keeps the
secrets out of the file: `printf %s "$TOKEN" | sha256sum`. To add or revoke a developer, edit the file and restart
rf-mcp. A token stays valid until its line is removed; use JWTs when tokens must expire.

Each developer keeps their token in an environment variable, and `rf-mcp init --url <url> --token-env <NAME>` writes
an entry that refers to it:

| agent | how the entry refers to the token |
| --- | --- |
| Claude Code | `"headers": {"Authorization": "Bearer ${NAME}"}` in `.mcp.json`; `claude mcp add --header` for the user |
| Codex | `bearer_token_env_var = "NAME"`; `codex mcp add --bearer-token-env-var` for the user |
| OpenCode | `"headers": {"Authorization": "Bearer {env:NAME}"}` |
| Copilot CLI (user) | `copilot mcp add --header "Authorization: Bearer ${NAME}"` |
| VS Code, Antigravity | no documented reference in headers: `init` prints the header to add by hand |

### JWT and single sign-on

rf-mcp checks a JWT's signature, issuer, audience, expiry and required scopes, and takes the identity from
`--identity-claim`. It does not run a sign-in flow, and it does not publish OAuth metadata
(`/.well-known/oauth-protected-resource`), so an agent cannot discover the identity provider and sign in by itself,
even though Claude Code, Codex, Copilot CLI and OpenCode support OAuth for MCP servers that advertise one. Two setups
work:

- **A token in an environment variable,** obtained with the company's own tool (for example a CLI that prints an
  access token for the audience `rf-mcp`), and referred to with `--token-env` as above.
- **A gateway** that signs the developer in and adds the token to each request; rf-mcp still checks it.

## How the project root is found

In server mode, each tool call works in one project root, chosen in this order:

1. The call's `root` argument.
2. `--root` / `RF_MCP_ROOT`, when set. Docker images and remote runners pin `/workspace` this way.
3. The client's workspace folders (MCP roots), when the client reports them. With one folder, that folder is used.
   With several, rf-mcp uses the one that contains its working directory. If none does, the call fails and asks
   the agent to pass `root`. rf-mcp asks only clients on the older, handshake-era MCP protocol: the 2026-07-28
   revision removed requests from the server to the client.
4. The server's working directory, walked up to the nearest folder with `.robot.toml`, `robot.toml`,
   `pyproject.toml`, `.git` or `.hg`. This is the order robotcode uses to find its own project root. Without any
   of them, the working directory itself is used.

Project skills (`.robotframework/skills/`) follow the same rules for every request, so they come from the
client's workspace folders even when the agent starts rf-mcp elsewhere. With several workspace folders, the
skills of all of them are served, and the first folder wins when two define a skill of the same name. Client
mode uses only the pinned root or step 4. Custom hints come from each call's root (see [Hints](#hints)). The server
instructions are built once at startup, from the pinned root or from step 4: they go out before the client reports
its folders.

How the agents start a stdio server, measured on 2026-11-11 with a probe server that logged its working directory
and the client's `initialize` request:

| agent | version | working directory | MCP protocol | roots |
| --- | --- | --- | --- | --- |
| Claude Code | 2.1.296 | the project | 2025-11-25 | yes: the project folder |
| Codex | 0.166.0 | the project | 2025-06-18 | no |
| Copilot CLI | 1.0.105 | the project | 2025-11-25 | no |
| Antigravity (`agy`) | 1.0.0 | the plugin folder (`.agents/plugins/<name>`) for a project plugin | 2025-11-25 | yes: the project folder |
| OpenCode | 2.2.7 | the project | 2025-11-25 | yes: the project folder |
| Copilot in VS Code (its own agent) | 1.145.2, 1.146.0 | the project for a workspace entry (`.vscode/mcp.json`); outside the project for a user entry | 2025-11-25 | yes: the workspace folders |
| Copilot CLI chats in VS Code | 1.0.103, 1.0.108 | the project (the first workspace folder) | 2025-11-25 | no |

All measured agents give rf-mcp's tools the right root: Claude Code, Antigravity, OpenCode and VS Code through
their roots (and the working directory), Codex and the Copilot CLI through the working directory. VS Code was
measured on 2026-11-12 and, with the real server, on 2026-11-16.

VS Code's own agent starts a user entry outside the project: in the user's home folder with 1.145.2, in `%TEMP%`
with 1.146.0 on Windows. Tool calls and project skills still get the project through its roots; the server
instructions then note that project skills are listed by `list_resources`, because they cannot be known at startup.

Copilot CLI chats in VS Code also start the servers of VS Code's user `mcp.json` (1.0.108). They report no roots,
so only the first workspace folder's project skills are served; tool calls for another folder pass it as `root`.

OpenCode starts MCP servers from its background service (`opencode serve --service`) and keeps them running after
`opencode run` ends. The command is therefore looked up on the service's `PATH`, not the one of the shell that
started `opencode run`.

In client mode, `root` is a path on the client machine and is passed on unchanged; see [Client mode](#client-mode).

## Which Python runs your tests

robotcode imports your libraries, so it has to run in the project's Python environment. For each project root,
rf-mcp picks that environment in this order:

1. `python` in `<root>/.robotframework/rf-mcp.toml`, for environments outside the project folder (Poetry, conda,
   hatch). A relative path is relative to the root:

   ```toml
   python = "envs/robot/bin/python"
   ```

2. `<root>/.venv`.
3. The activated virtual environment (`VIRTUAL_ENV`), then a `robotcode` on `PATH`.
4. rf-mcp's own environment.

What runs in the chosen environment:

- **rf-mcp's own environment** (rf-mcp is installed in the project): its robotcode runs directly.
- **An environment with robotcode `2.9.0` or newer:** that robotcode runs directly. A 2.9.0 pre-release counts as older.
- **An environment without robotcode, or with an older one:** rf-mcp adds its own robotcode version on top with
  `uv run --no-project --python <interpreter> --with "robotcode[all]==<version>"`, plus one `--with` per robotcode
  sub-package at the same version, so the layer matches rf-mcp's own robotcode exactly. This needs
  [uv](https://docs.astral.sh/uv/). The project environment is not changed: uv keeps robotcode in its cache. The
  first call per robotcode version takes about ten seconds while uv downloads it; later calls add about 0.1 s.

If step 4 runs for a project that is not rf-mcp's own environment, the project's libraries are not visible. The
result then carries a `warning` that says so and names the fix, and `rf_analyze` marks the resulting import errors
as "not a project defect". `rf-mcp doctor` shows which environment a project gets and why.

## robot.toml

rf-mcp does not have its own project file. Paths, `python-path`, variables, listeners and profiles come from
`robot.toml` (and `pyproject.toml` `[tool.robot]`), exactly as for `robotcode` on the command line. To check what a
profile resolves to, ask for `rf_discover` with `action='profile_show'` and `profile='<name>'`.

robotcode resolves the configuration, not rf-mcp. It merges the user-level `robot.toml`, then `pyproject.toml`
`[tool.robot]`, `robot.toml` and `.robot.toml`, and applies the call's `profile` or the `default-profiles`.

- **Paths:** when a call gives no `paths`, rf-mcp passes `-dp .`. robotcode then runs or lists the configured
  `paths`, and the project root only when none are configured.
- **Output folder:** before a REPL or debug session starts, rf-mcp creates the output folder robotcode reports. With
  no `output-dir` that is robotcode's default, `results`. `rf_results action='merge'` without `output_path` writes
  `merged.xml` there, or to the `[rebot]` `output-dir` when one is set.
- **Settings robotcode can't evaluate:** a setting robotcode can't evaluate, such as an `expr` that raises an error,
  counts as unset.
- **When changes take effect:** rf-mcp keeps what robotcode reported until `pyproject.toml`, `robot.toml` or
  `.robot.toml` in the root changes. A change to the user-level `robot.toml` takes effect after one of those files
  changes, or after a restart.

## Skills

Skills are folders with a `SKILL.md` and optional `references/*.md`. rf-mcp serves them over MCP as
`skill://<name>/SKILL.md` and `skill://<name>/references/<file>` (SEP-2640), and adds the tools `list_resources`
and `read_resource` for agents that can only call tools. When two sources contain a skill with the same folder
name, the first one wins:

1. project skills in `<root>/.robotframework/skills/`
2. folders given with `--skills-dir` / `RF_MCP_SKILLS_DIR`, in order
3. the official skills of the `robotframework-plugins` package
   ([MarketSquare/robotframework-plugins](https://github.com/MarketSquare/robotframework-plugins)), which is
   installed with rf-mcp, for example `rf-browser`, `rf-selenium` and `rf-requests`
4. the built-in skills `rf-robotcode` (tool routing, triage, debugging, REPL authoring, results, analysis,
   configuration), `rf-locators` (Browser, SeleniumLibrary, AppiumLibrary and PlatynUI locators, shadow DOM, iframes)
   and `rf-requests` (RequestsLibrary for REST, SOAP/XML and GraphQL)

So a company that runs rf-mcp centrally overrides an official skill by putting a folder of the same name into its
`--skills-dir`, and an official skill replaces a built-in one of the same name (`rf-requests`). rf-mcp reads the
official package only through its public `robotframework_plugins.bundle` API; a version with a catalogue format
rf-mcp does not support is skipped with a warning, which `rf-mcp doctor` shows too.

`--skills-dir` also takes a clone or mirror of a plugin repository such as robotframework-plugins: rf-mcp serves the
skills of every `plugins/*/skills/` folder in it and reads each `plugins/*/catalog.yaml` to match skills to the
project's libraries.

A minimal project skill:

```markdown
---
name: shop-conventions
description: Page objects, test data and naming rules of the shop tests. Read before writing or changing a test.
---

- Keywords for pages live in `resources/pages/<page>.resource`; tests never use locators directly.
- Test data comes from `data/*.yaml` via `Load Test Data`, never inline.
- Test names start with the ticket id: `WEB-123 Checkout With Voucher`.
```

`rf-mcp sync-skills` copies the active skills into an agent's skill folder for agents that read skills from disk.

### Newer official skills

The official skills change faster than `robotframework-plugins` is released to PyPI. By default rf-mcp serves the
content of the installed package (`bundled`): it works offline and gives the same skills on every machine with the
same versions. To serve a newer state of the
[repository](https://github.com/MarketSquare/robotframework-plugins) instead, set a channel:

| channel | content |
| --- | --- |
| `bundled` (default) | the installed `robotframework-plugins` package |
| `stable` | the latest release; every release moves it |
| `main` | everything merged: reviewed and checked by CI, but not released |
| a release tag, for example `v5.0.0` | that release |
| a full commit SHA | that commit; never refreshed |

The repository removes its `latest` branch. A server whose channel is still `latest` keeps serving the snapshot it
has and logs the failed refresh; set the channel to `stable` instead.

```bash
rf-mcp init --scope user --agent all --official-skills stable --write   # writes RF_MCP_OFFICIAL_SKILLS=stable
rf-mcp update-skills --ref stable                                         # fetch it now
```

rf-mcp never uses the network while starting. It serves the snapshot it last fetched for the channel, or the
installed package's skills while there is none yet. `rf-mcp doctor` says which, with the commit and fetch time. In
the background it fetches a branch or tag again once every `RF_MCP_OFFICIAL_SKILLS_REFRESH` hours (24 by default),
and serves the new snapshot from the next start, so a session never sees its skills change. A long-running HTTP
server picks it up when it is restarted. When GitHub cannot be reached, the server keeps what it has and logs the
failure once.

The download goes through the package's own `bundle.fetch()`: it asks `api.github.com` for the commit and loads the
commit's archive from `codeload.github.com`. Snapshots are kept per commit in the package's cache
(`%LOCALAPPDATA%\robotframework-plugins\snapshots`, or `~/.cache/robotframework-plugins/snapshots`, about 1 MB
each), and rf-mcp records which commit it fetched for each channel in `rf-mcp/official-skills.json` next to it.

In a company network, the package reads these variables from the server's environment (put them in the agent's
`env` block next to `RF_MCP_OFFICIAL_SKILLS`):

| variable | use |
| --- | --- |
| `ROBOTFRAMEWORK_PLUGINS_SOURCE` | a GitHub-compatible API to fetch from instead of github.com: GitHub Enterprise (`https://ghe.example.com/api/v3`) or an artifact manager's GitHub remote |
| `ROBOTFRAMEWORK_PLUGINS_TOKEN` | a token for that source; with github.com, `GITHUB_TOKEN` also works. Without one GitHub allows 60 API calls an hour per IP address, shared by everyone behind the same company address |
| `HTTPS_PROXY`, `NO_PROXY` | the proxy |
| `SSL_CERT_FILE` | a CA bundle that contains the company CA, for a proxy that re-signs TLS |

The token goes only to the source's own host, never through a redirect or over plain HTTP.

For a machine without internet access, or a Docker image, fetch the snapshot where the network is available and keep
it with the image:

```bash
rf-mcp update-skills --ref stable            # in the image build, then run the server with RF_MCP_OFFICIAL_SKILLS=stable
RF_MCP_OFFICIAL_SKILLS_REFRESH=0 rf-mcp      # never try to refresh it
```

`update-skills` prints the commit and folder it stored and exits 1 when the fetch fails. Without `--ref` it fetches
the channel set in `RF_MCP_OFFICIAL_SKILLS`.

`main` has been reviewed but not released. Skills are instructions to the agent, so a team that wants only released
content stays on `bundled` or uses `stable`. A clone of the repository as `--skills-dir` (see
[Skills](#skills)) is the other way to follow it, updated with `git pull` instead of by rf-mcp.

### Skills for the project's libraries

In server mode rf-mcp lists the packages installed in the environment that runs the project's robotcode, and matches
them against the skill catalogues: `plugins/*/catalog.yaml` in `--skills-dir` folders, the official package's
catalogue, and a small built-in one for `rf-locators` and `rf-requests`. The first tool result of a session for a
project root then carries up to three matches:

```json
"project_skills": [
  {"library": "Browser", "installed": "20.1.0", "skill": "skill://rf-browser/SKILL.md", "supported": true},
  {"library": "RequestsLibrary", "installed": "0.8.0", "skill": "skill://rf-requests/SKILL.md", "supported": false,
   "versions": ">=0.9.7"}
]
```

`supported` says whether the installed version is in the range the skill was written for. A library covered by a
skills folder is not matched again by the official or built-in catalogue. Without a project environment (rf-mcp's
own robotcode runs the tests, see [Which Python runs your tests](#which-python-runs-your-tests)) there is nothing to
match. A company catalogue uses the same format:

```yaml
# <skills-dir>/plugins/acme/catalog.yaml, next to <skills-dir>/plugins/acme/skills/acme-robot/SKILL.md
name: acme
libraries:
  - name: AcmeLibrary
    package: acme-robot        # the distribution name on your package index
    versions: ">=3,<4"         # optional
    skills: [acme-robot]       # optional, see below
```

Without `skills`, the plugin's skills whose name contains the library's name (without a `Library` suffix) are
named, for example `rf-browser` for Browser, or every skill of the plugin when none is.

## Hints

`rf_diagnose`, failing `rf_run` results and `rf_analyze` diagnostics carry ranked recovery hints. The built-in rules
cover Browser, SeleniumLibrary, AppiumLibrary, RequestsLibrary, PlatynUI, BuiltIn and robotcode sessions. Projects add
their own in `.robotframework/hints.toml` (or the file given with `--hints-file`):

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
applies_to = ["runtime", "static"]
skills = ["skill://corp-auth/references/sso.md"]
```

| field | meaning |
| --- | --- |
| `id`, `title` | Identifier and short title shown with the hint. |
| `error_pattern` | Regular expression matched against the error text (alias `pattern`). |
| `keyword_pattern`, `arg_pattern`, `library_pattern` | Optional regular expressions for the keyword, its arguments and the library. |
| `message` | The advice; alternatively `explanation` and `suggestion`. |
| `fix_examples` | Lines the agent can copy (alias `examples`). |
| `relevance` | Ranking against other hints, default 90 (alias `priority`). |
| `applies_to` | `runtime` (failed runs and sessions), `static` (`rf_analyze` diagnostics) or both (default). |
| `skills` | Optional `skill://` links to the section that explains the fix, in order of preference. The hint carries the first one the server serves for the call's root as `skill`, for example a company skill from `--skills-dir`; when none is served, the hint has no `skill`. |

The built-in rules link the official library skills first and the built-in ones second, for example a strict-mode
violation links `skill://rf-browser/references/locators.md`, or `skill://rf-locators/references/browser.md` when the
official skills are not installed.

Every tool that attaches hints uses the call's project: the `--hints-file` when one is set, else
`<call root>/.robotframework/hints.toml`, else the built-in rules alone. An edited `hints.toml` applies on the next
call, without a restart. In client mode the server cannot read the client's files, so its own `--hints-file` (or its
startup root's `hints.toml`) applies.

A file that does not parse, or a rule with an invalid regular expression or a `skills` entry that is not a `skill://`
link, is skipped with a warning naming the file, line and rule id; the other rules stay active. The first response
that uses such a file carries the warning, once per version of the file; `rf-mcp doctor` and the server instructions
list skipped entries of the startup project's file.

## OpenTelemetry

Install `rf-mcp[otel]` and pass `--otel-endpoint http://localhost:4318` (or set `OTEL_EXPORTER_OTLP_ENDPOINT`).
rf-mcp exports over OTLP/HTTP:

- spans `rf_mcp.discover`, `rf_mcp.analyze`, `rf_mcp.doc`, `rf_mcp.run`, `rf_mcp.results`, `rf_mcp.repl`,
  `rf_mcp.debug` and `rf_mcp.diagnose`, nested under the FastMCP server spans;
- metrics `rf_mcp.commands.total`, `rf_mcp.command.duration_ms`, `rf_mcp.hints.generated`, `rf_mcp.skills.read` and
  `rf_mcp.skills.pointed` (attributes `skill` and `source`: `project_skills` or `hint`), so you can compare the skills
  rf-mcp pointed to with the ones agents read.

Without an endpoint, or without the extra installed, telemetry is off and costs nothing.
