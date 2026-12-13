# Proposal

## Why

rf-mcp's remote setups (Mode 2, a remote test runner, and Mode 3, a client-mode server) serve the MCP tools over
HTTP. Nothing protects that endpoint, and the 2026-12-12 review with live experiments showed what anyone who can reach it can do:

- **No authentication, and no Host or Origin check.** FastMCP 4.2 ships both protections switched off, and rf-mcp
  turns neither on. A request with a foreign `Origin` or `Host` header gets HTTP 200. The Docker images bind
  `0.0.0.0`.
- **`--root` is not a boundary.** A call's `root` argument replaces it (`config.py:105-109`). Through
  `rf_discover action='read'`, which is annotated read-only and so may be approved without asking, the review read
  `C:/Windows/win.ini`. `rf_results` (`extract_dir`, the merge output), `rf_run` (`outputdir`) and `rf_repl` (`save_path`)
  write wherever they are pointed.
- **`--mode client` can be bypassed.** A call's `target="server"` replaces the configured mode
  (`config.py:82-86`), so a client-mode server, which is meant only to return commands, runs robotcode, and with it
  any Python in a `.robot` file, on the server.
- **Other gaps.** Synchronized `files` have no size or count limit. `rf_discover action='read'` loads each file whole
  before cutting it to the output limit. The VNC image runs `x11vnc -nopw`, so the display and the browser session
  in it are open to anyone who can reach port 5900 or 6080.

Until this is fixed, the docs can only say "trusted network only", and the README shows `--host 0.0.0.0` without that
warning.

## What Changes

- **BREAKING (HTTP and SSE only):** The Host and Origin checks are always on. Loopback hostnames and the bind
  address are allowed. `--allowed-host` and `--allowed-origin` (with `RF_MCP_ALLOWED_HOSTS` and
  `RF_MCP_ALLOWED_ORIGINS`) add more. A request that fails a check gets 421 or 403 before it reaches an MCP session.
- **BREAKING (HTTP and SSE only):** Bearer-token authentication, with one identity per developer. Every request
  must send `Authorization: Bearer <token>`, checked by one of three methods:
  - a shared token from `RF_MCP_TOKEN` or `--token-file`, for a single-user runner; its identity is `shared`;
  - a tokens file (`--tokens-file`), one line per developer with an identity and a token or its SHA-256 hash,
    for a central server without an identity provider; the identity is that line's name;
  - JWTs from the company's identity provider (`--jwt-jwks-uri`, `--jwt-issuer`, `--jwt-audience`), for single
    sign-on; the identity is a configurable claim (`--identity-claim`, default `sub`).
- Each call carries the caller's identity. Tools and later changes can use it for state per developer, such as
  failure streaks and reported runs, and OpenTelemetry spans record it as `enduser.id`. A server without
  authentication gives every call the identity `anonymous`.
- A server that can run robotcode (mode `server`, or `auto` resolving to server) and binds to an address other than
  loopback refuses to start without one of the three methods. The error names `RF_MCP_TOKEN`, `--tokens-file`, the
  JWT options and the explicit opt-out `--allow-unauthenticated`, which is meant for deployments where a proxy
  authenticates. A `--mode client` server may start without authentication, because it cannot run anything (next
  point); it logs that all callers then share the identity `anonymous`. stdio does not change.
- **BREAKING:** A server started with `--mode client` rejects `target="server"` with an error. A server started with
  `--mode server` or `auto` keeps the per-call override. The 2026-12-12 client-mode experiments confirmed the need:
  Copilot CLI passed `target="server"` three times to a central client-mode server, and that server ran robotcode
  in its own folder.
- **BREAKING (HTTP and SSE only):** On HTTP, the call's root must be the startup root (`--root`, or the root found
  from the working directory) or a folder inside it. The server-side path arguments must also resolve inside the
  call's root. These are `paths`, `files` keys, `output_path`, `baseline`, `merge_inputs`, `extract_dir`,
  `outputdir`, `output`, `rerunfailed`, `save_path`, `source`, `variable_files` and file breakpoints. A path outside
  the root fails with an error that names the argument. MCP roots that lie outside the startup root are ignored. On
  a remote server they are paths on the client's machine. stdio does not change, because there the agent already
  has a shell.
- `rf_results` is annotated as writing files, because `merge` and `extract_dir` write. It is no longer read-only.
- Limits on `files` sync: at most 200 files and 5 MB of text per call. A call over either limit writes nothing.
- `rf_discover action='read'` reads at most enough bytes to fill the output limit, instead of loading the whole file.
- The VNC image takes `VNC_PASSWORD` and refuses to start the VNC and noVNC services without it. The Docker images
  document the `RF_MCP_TOKEN` setting they now need.
- `rf-mcp init --url` gains `--token-env NAME`. It writes a header that refers to the environment variable, never
  the token itself. This works for the agents whose config formats support that reference; for the others, `init`
  prints the header to add by hand.
- Docs (README, `CONFIGURATION.md`, `DOCKER.md`, `GETTING_STARTED.md`) gain a security section. It explains the
  three authentication methods and when to use each. It also states what identity does not yet change: on a
  server-mode runner, all authenticated clients can still see and stop each other's sessions.

## Capabilities

### New Capabilities
- `remote-access-security`: who may reach an HTTP or SSE server. Covers authentication with an identity per caller,
  Host and Origin checks, confinement to the root, limits on synced and read files, and the VNC password.

### Modified Capabilities
- `hybrid-execution-modes`:
  - "Project root resolved per call": on HTTP, the call's root must lie inside the startup root, and outside MCP
    roots are ignored.
  - "Zero-daemon client execution mode for remote MCP servers": `--mode client` can no longer be overridden.
  - "Remote test runner mode with workspace file synchronization": the sync limits, and the root confinement of the
    files it writes.
- `robotcode-mcp-tools`: "Server-side results inspection and diffing via robotcode results" adds a scenario that
  `rf_results` is annotated as writing files.
- `opentelemetry-observability`: "OpenTelemetry trace spans for robotcode operations and hinting" adds the caller
  identity (`enduser.id`) to the `rf_mcp.*` spans.

## Impact

- **Code:**
  - `src/robotmcp/config.py`: new options and the confinement check.
  - `src/robotmcp/entry.py`: the guard and the start-up refusal.
  - `src/robotmcp/auth.py` (new): the shared-token and tokens-file verifiers, the JWT verifier setup, and
    `caller_identity()`.
  - `src/robotmcp/telemetry.py`: `enduser.id` on the spans.
  - `src/robotmcp/server.py`: the mode lock, path checks and the `rf_results` annotation.
  - `src/robotmcp/client_roots.py`: ignore MCP roots outside the startup root on HTTP.
  - `src/robotmcp/runner/workspace_sync.py`: the limits and the bounded read.
  - `src/robotmcp/onboarding/agent_config.py` and `cli.py`: `--token-env`.
- **Docker:** `docker/Dockerfile`, `docker/Dockerfile.vnc` and `docker/supervisord.conf`.
- **Dependencies:** none new. FastMCP 4.2's own Host and Origin guard, its `TokenVerifier` interface and its
  `JWTVerifier` are used.
- **Users:**
  - Existing Docker and HTTP deployments must set `RF_MCP_TOKEN`, and configure clients to send it, or start with
    `--allow-unauthenticated`.
  - A browser-based client on another origin needs `--allowed-origin`.
  - Agents that passed a `root` outside the pinned root on HTTP get an error instead.
- **Not in scope:**
  - Using the identity for state per developer: failure streaks and reported runs come with the follow-up change
    `central-client-mode`.
  - Scoping `stop_scope='all'` to one client, binary or delete sync, and returning artifacts. These are separate
    follow-ups from the same review.
  - Running an OAuth authorization flow in rf-mcp. rf-mcp only validates tokens; getting them is left to the
    identity provider and the agent.
