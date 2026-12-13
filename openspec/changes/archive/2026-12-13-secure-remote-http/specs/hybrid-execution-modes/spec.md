# Spec Delta

## MODIFIED Requirements

### Requirement: Remote test runner mode with workspace file synchronization
The system SHALL support running in `server` mode over Streamable HTTP on a remote host or container where browsers, devices, or desktop environments reside, allowing the client agent to synchronize inline `.robot`, `.resource`, or `robot.toml` files to the remote workspace before executing `robotcode`.

#### Scenario: Local agent runs modified suite on remote browser container
- **WHEN** a local coding agent connects to a remote `rf-mcp` HTTP server and passes inline `files` (`{"tests/login.robot": "..."}`) to `rf_run` or `rf_repl`
- **THEN** the remote `rf-mcp` writes the synchronized files into the workspace root on the remote runner (they persist there for later calls), executes `robotcode`, and returns the execution results, the list of `synced_files`, and any extracted artifacts

#### Scenario: Path traversal in synchronized files is rejected
- **WHEN** an agent passes `files={"../escape.robot": "..."}`
- **THEN** the tool fails with a path-traversal error and writes nothing outside the workspace root

#### Scenario: Synchronized files cannot leave the startup root
- **WHEN** an agent calls a remote runner started with `--root /workspace` with `root="/tmp"` and `files={"x.robot": "..."}`
- **THEN** the tool fails with an error naming `root` and writes nothing

#### Scenario: Synchronization is all or nothing
- **WHEN** an agent passes 201 entries in `files`
- **THEN** the tool fails naming the 200-file limit and writes none of them

### Requirement: Zero-daemon client execution mode for remote MCP servers
The system SHALL support running in `client` execution mode (`--mode client` or per-call `target="client"`) where a remote `rf-mcp` server does not require any custom client daemon and instead returns shell-safe `robotcode` and `robotcode -f json session` command plans for the coding agent to execute locally via its terminal tool. A server started with `--mode client` (or `RF_MCP_MODE=client`) SHALL reject a call with `target="server"` with an error, and SHALL NOT start `robotcode` for any call.

#### Scenario: Synthesize PowerShell-safe session and CLI commands protecting RF variables
- **WHEN** an agent on Windows PowerShell calls `rf_repl` (`action="send"`) or `rf_run` against a `client`-mode `rf-mcp` server with Robot Framework variables such as `${items}`
- **THEN** `rf-mcp` returns a PowerShell-safe `robotcode -f json session send <id> '...'` (or `robotcode robot`) command that single-quotes `${items}` to prevent shell expansion and sets `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`

#### Scenario: Synthesized PowerShell commands execute correctly
- **WHEN** the synthesized PowerShell 7 commands for `session start repl`, a `send` containing `${items}`, a multi-line `FOR ... END` block, and a `.save -t "It's Saved" <path>` are executed in sequence
- **THEN** every command exits `0`, `${items}` reaches `robotcode` unexpanded, the `FOR` block runs as one input, and the saved file contains a test named `It's Saved`

#### Scenario: Client-mode server refuses server execution
- **WHEN** a server started with `--mode client` receives `rf_run` with `target="server"`
- **THEN** the call fails with an error saying the server only returns commands, and no `robotcode` process starts

#### Scenario: Server-mode server still returns commands on request
- **WHEN** a server started with `--mode server` receives `rf_run` with `target="client"`
- **THEN** it returns the command for the client's shell, as before

### Requirement: Project root resolved per call
In `server` mode the system SHALL resolve each call's project root in this order: the call's `root` argument; the `--root` option or `RF_MCP_ROOT`; the client's MCP roots; the server's working directory. A root from the working directory SHALL be the nearest folder at or above it that contains `.robot.toml`, `robot.toml`, `pyproject.toml`, `.git` or `.hg`, or the working directory itself when there is none.

#### Scenario: The root argument wins
- **WHEN** a stdio server started with `--root /srv/a` receives `rf_run` with `root="/srv/b"`
- **THEN** the run uses `/srv/b`

#### Scenario: The root argument stays inside the startup root on HTTP
- **WHEN** an HTTP server started with `--root /srv/a` receives `rf_run` with `root="/srv/b"`
- **THEN** the call fails with an error naming `root` and `/srv/a`

#### Scenario: A pinned root wins over the client's roots
- **WHEN** a server started with `--root /workspace` receives a call without `root` from a client that reports the MCP root `file:///home/dev/shop`
- **THEN** the call uses `/workspace`

#### Scenario: The client's single MCP root is used
- **WHEN** a server started without `--root` receives a call without `root` from a client that reports exactly one `file://` root
- **THEN** the call uses that folder as the project root

#### Scenario: A remote client's MCP root is ignored
- **WHEN** an HTTP server started without `--root` in `/workspace` receives a call without `root` from a client that reports the MCP root `file:///C:/Users/dev/shop`
- **THEN** the call uses `/workspace`

#### Scenario: A server started in a subfolder finds the project
- **WHEN** a server started without `--root` in `<project>/tests/ui`, by a client without MCP roots, receives a call without `root`, and `<project>/robot.toml` exists
- **THEN** the call uses `<project>` as the project root
