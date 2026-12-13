# remote-access-security Specification

## Purpose
Defines who may reach an rf-mcp server over HTTP or SSE and what a call may touch there: authentication, Host and
Origin checks, confinement to the project root, limits on synchronized and read files, and access to the VNC display.

## Requirements
### Requirement: Host and Origin headers are checked on HTTP transports
On `http` and `sse` transports the system SHALL reject a request whose `Host` header names a host outside the allowed
hosts with HTTP 421, and a request whose `Origin` header names an origin outside the allowed origins with HTTP 403,
before the request reaches an MCP session. Loopback names and the bind address SHALL always be allowed; configured
hosts and origins SHALL be added to them.

#### Scenario: Foreign Origin is rejected
- **WHEN** a server listening on `127.0.0.1:8000` receives a request with `Origin: http://evil.example`
- **THEN** it answers 403 and no tool runs

#### Scenario: Rebinding Host is rejected
- **WHEN** a server bound to `127.0.0.1` receives a request with `Host: attacker.example:8000`
- **THEN** it answers 421

#### Scenario: Configured host is accepted
- **WHEN** a server started with `--host 0.0.0.0 --allowed-host test-runner` and a token receives an authenticated request with `Host: test-runner:8000`
- **THEN** the request reaches the MCP session
### Requirement: Bearer token authentication on HTTP transports
When a shared token, a tokens file or JWT settings are configured, every request on `http` and `sse` SHALL carry
`Authorization: Bearer <token>`, and a missing or rejected token SHALL get HTTP 401 with no tool run. Static tokens
SHALL be compared in constant time, and no token SHALL appear in logs, tool responses, spans or server instructions.

#### Scenario: Request without a token
- **WHEN** a server started with `RF_MCP_TOKEN` set receives `tools/call rf_run` without an `Authorization` header
- **THEN** it answers 401 and starts no robotcode process

#### Scenario: Request with the shared token
- **WHEN** the same server receives the call with `Authorization: Bearer <the token>`
- **THEN** the call runs as before

#### Scenario: Personal token from the tokens file
- **WHEN** a server started with a tokens file holding `alice sha256:<hash of t1>` and `bob <t2>` receives a call with `Authorization: Bearer t1`
- **THEN** the call runs, and a call with a token in neither line gets 401

#### Scenario: Duplicate identity in the tokens file
- **WHEN** the tokens file names `alice` on two lines
- **THEN** the server exits before listening, with an error naming the second line

#### Scenario: JWT from the company identity provider
- **WHEN** a server started with `--jwt-jwks-uri`, `--jwt-issuer https://idp.example` and `--jwt-audience rf-mcp` receives a call with a JWT signed by a key from that JWKS, issued by `https://idp.example` for `rf-mcp`
- **THEN** the call runs, and a JWT with another issuer or audience, an expired one, or one without the identity claim gets 401
### Requirement: Each call has a caller identity
The system SHALL give each tool call the identity of its caller: `shared` for the shared token, the line's identity for
a tokens-file token, the value of the claim named by `--identity-claim` (default `sub`) for a JWT, and `anonymous`
without authentication. Tools SHALL be able to read it, and it SHALL NOT contain the token.

#### Scenario: Two developers on one central server
- **WHEN** `alice` and `bob` call the same server with their personal tokens
- **THEN** their calls carry the identities `alice` and `bob`

#### Scenario: Identity from a configured claim
- **WHEN** a server started with `--identity-claim preferred_username` receives a JWT whose `preferred_username` is `a.miller`
- **THEN** the call's identity is `a.miller`

#### Scenario: Stdio has no authentication
- **WHEN** a stdio server receives a call
- **THEN** the call's identity is `anonymous`
### Requirement: An exposed executing server needs authentication
A server that can run robotcode (mode `server` or `auto`) on `http` or `sse` bound to a non-loopback address SHALL
refuse to start without an authentication method unless started with `--allow-unauthenticated`, naming the options in
the error. A `--mode client` server and a loopback-bound server SHALL start without one.

#### Scenario: Docker-style start without authentication
- **WHEN** rf-mcp starts with `--mode server --transport http --host 0.0.0.0` and no authentication method
- **THEN** it exits non-zero before listening, with a message naming `RF_MCP_TOKEN`, `--tokens-file` and `--allow-unauthenticated`

#### Scenario: Explicit opt-out behind a proxy
- **WHEN** the same start adds `--allow-unauthenticated`
- **THEN** the server starts and logs a warning that anyone who can reach the port can run code on the host

#### Scenario: Client-mode server on all interfaces
- **WHEN** rf-mcp starts with `--mode client --transport http --host 0.0.0.0` and no authentication method
- **THEN** the server starts and logs that all callers share the identity `anonymous`
### Requirement: Calls on HTTP transports stay inside the startup root
On `http` and `sse` transports in `server` mode the system SHALL reject a call whose `root` is neither the startup root (`--root` or the root found from the working directory) nor a folder inside it, and a server-side path argument that resolves outside the call's root, with an error naming the argument. MCP roots outside the startup root SHALL be ignored. On `stdio` nothing is restricted.

#### Scenario: Root argument outside the pinned root
- **WHEN** an HTTP server started with `--root /workspace` receives `rf_discover action="read"` with `root="C:/Windows"` or `root="/etc"`
- **THEN** the call fails with an error naming `root` and reads nothing

#### Scenario: Sub-project root is allowed
- **WHEN** the same server receives `rf_run` with `root="/workspace/packages/web"`
- **THEN** the run uses `/workspace/packages/web`

#### Scenario: Write target outside the root
- **WHEN** the same server receives `rf_results action="log"` with `extract_dir="../../tmp/x"`, or `rf_repl action="save"` with `save_path="/etc/x.robot"`, or `rf_run` with `outputdir="/tmp/out"`
- **THEN** the call fails with an error naming that argument and writes nothing

#### Scenario: stdio keeps the free root
- **WHEN** a stdio server started with `--root /srv/a` receives `rf_run` with `root="/srv/b"`
- **THEN** the run uses `/srv/b`
### Requirement: Synchronized files are limited
A call SHALL synchronize at most 200 `files` entries and at most 5 MB of UTF-8 text in total. A call over either limit SHALL fail with an error that states the limit and SHALL write none of its files.

#### Scenario: Oversized sync
- **WHEN** an agent calls `rf_run` with `files` holding 6 MB of text
- **THEN** the call fails naming the 5 MB limit, no file is written and no run starts
### Requirement: Project file reads are bounded
`rf_discover action="read"` SHALL read from each file at most the bytes needed to fill the remaining output limit, and SHALL report a file cut this way as truncated, so a large file never loads whole into the server's memory.

#### Scenario: Very large log file
- **WHEN** an agent reads a 2 GB text file with `rf_discover action="read"`
- **THEN** the response holds its first characters up to the output limit, lists it under `truncated`, and the server's memory does not grow by the file size
### Requirement: The VNC display requires a password
The VNC image SHALL start its VNC and noVNC services only when `VNC_PASSWORD` is set, and SHALL require that password for VNC and noVNC connections. Without it the container SHALL log why and leave both services stopped.

#### Scenario: VNC image without a password
- **WHEN** the VNC image starts without `VNC_PASSWORD`
- **THEN** ports 5900 and 6080 accept no viewer session, and the log names `VNC_PASSWORD`

#### Scenario: VNC image with a password
- **WHEN** it starts with `VNC_PASSWORD` set
- **THEN** a viewer connects only after entering that password
### Requirement: Client configuration refers to the token, never contains it
`rf-mcp init --url <url> --token-env <NAME>` SHALL write a client entry that sends `Authorization: Bearer` with the value of the environment variable `<NAME>` for each agent whose configuration format can refer to an environment variable. For other agents it SHALL print the header to add by hand. It SHALL never write a token value into a file.

#### Scenario: Claude Code project entry
- **WHEN** a user runs `rf-mcp init --agent claude --url http://runner:8000/mcp --token-env RF_MCP_TOKEN --write`
- **THEN** `.mcp.json` holds an `rf-mcp` entry whose `Authorization` header refers to `${RF_MCP_TOKEN}`, and no token value appears in the file
