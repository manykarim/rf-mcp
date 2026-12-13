# Design

## Context

- **Transport:** `entry.py` calls `server.run(transport=..., host=..., port=...)` with no other arguments.
  - FastMCP 4.2.6 has a Host and Origin guard, `HostOriginGuardMiddleware`, enabled through `host_origin_protection`
    with `allowed_hosts` and `allowed_origins`. It is off by default (`settings.http_host_origin_protection = False`).
  - FastMCP authenticates bearer tokens through any `TokenVerifier` passed as `FastMCP(auth=...)`. Its
    `StaticTokenVerifier` looks tokens up in a dict and is marked "never use this in production".
  - FastMCP 4.2.6 also ships `JWTVerifier` (JWKS URI or public key, issuer, audience, required scopes) and
    `MultiAuth`, which tries several verifiers in turn. A tool reads the verified token with
    `fastmcp.server.dependencies.get_access_token()`, which returns an `AccessToken` with `client_id`, `subject` and
    `claims`.
- **Roots:** `ServerConfig.resolve_root` returns the call's `root` unchanged when one is given.
  - `ClientRoots` fills a missing `root` from the client's MCP roots only when `--root` is not set.
  - `sync_inline_files` and `read_project_files` already reject paths that leave the call's root. Other server-side
    paths go to robotcode unchecked.
- **Mode:** `ServerConfig.resolved_mode(override)` lets the call's `target` win over the configured mode in every case.
- **Docker:** both images start `robotmcp --transport http --host 0.0.0.0 --mode server --root /workspace`.
  `supervisord.conf` runs `x11vnc -nopw`, and `websockify` serves noVNC on 6080.

## Goals / Non-Goals

**Goals:**
- Make the remote setups safe to put on a shared network, using the guard and auth interfaces FastMCP already has.
  rf-mcp adds no HTTP code of its own.
- Fail closed when exposed: an executing server on a non-loopback address does not start until a token or an explicit
  opt-out is given.
- Keep stdio behaviour exactly as it is. Locally the agent has a shell anyway, so a jail there would only get in the
  way.

**Non-Goals:**
- **Sandboxing robotcode itself:** an authenticated client can still run any Python through a `.robot` file inside the
  root. Authentication is the security boundary. The root confinement is a guardrail against confused or
  prompt-injected agents, and it keeps tools that clients may auto-approve, such as `rf_discover read`, inside the
  project.
- **Running an OAuth flow, state per developer, and scoping session stops per client.** rf-mcp validates tokens and
  passes on the identity; it does not issue tokens. The follow-up change `central-client-mode` uses the identity for
  state per developer. Scoping session stops stays a later change, and the docs say so.
- **TLS:** that is left to a reverse proxy, as the docs already assume for hosted setups.

## Decisions

1. **Host and Origin checks: FastMCP's guard in strict mode, on every HTTP or SSE start.**
   - `entry.py` passes `host_origin_protection=True` plus the configured `allowed_hosts` and `allowed_origins`.
   - Strict mode always allows loopback names and the bind address (unless it is `0.0.0.0`).
     - A Docker container reached as `localhost:8000` through a port mapping works unchanged.
     - A container reached by its service name needs `--allowed-host <name>`. `*` turns the Host check off for
       deployments behind a proxy that rewrites Host.
   - A request without an `Origin` header passes; non-browser MCP clients do not send one. So the Origin check only
     affects browsers, which is the DNS-rebinding and CSRF case.
   - *Alternative:* FastMCP's `"auto"` mode. It skips the Host check on non-loopback binds unless allowlists are given,
     which leaves the Docker default unchecked. Strict is one rule that is easy to document.

2. **Authentication: three methods, each giving an identity.** A central server serves many developers, and later
   features (failure streaks, reported runs, history) need to tell them apart. A single shared token can't do that.
   - **Shared token**, for a runner used by one person or one pipeline. It comes from `RF_MCP_TOKEN`, or from
     `--token-file` for Docker secrets and Kubernetes. A file wins over the environment variable, and trailing
     whitespace is stripped. The identity is `shared`.
   - **Tokens file** (`--tokens-file`, `RF_MCP_TOKENS_FILE`), for a central server without an identity provider. One
     line per developer: `<identity> <token>` or `<identity> sha256:<hex>`, so the file need not hold the secrets.
     Blank lines and `#` comments are skipped. Identities must be unique, and a duplicate stops the start with the
     line number. The file is read at start-up; a change needs a restart (a reload signal can come later). The token
     goes into each developer's agent config through `rf-mcp init --token-env`, so it works with every agent that can
     send a header.
   - **JWT** (`--jwt-jwks-uri` or `--jwt-public-key`, plus `--jwt-issuer`, `--jwt-audience`, optional
     `--jwt-required-scope`), for companies with single sign-on. FastMCP's `JWTVerifier` checks the signature and
     the claims. The identity is the claim named by `--identity-claim` (default `sub`; for example
     `preferred_username` or `email`); a token without that claim is rejected. rf-mcp does not run an OAuth flow.
     The agent or a company tool obtains the token, and a gateway that adds it also works.
   - **Checking:** the shared-token and tokens-file verifiers compare with `hmac.compare_digest`, against every entry
     so the time doesn't reveal which one matched. Hashed entries compare the SHA-256 of the presented token. Each
     returns an `AccessToken` whose `client_id` is the identity. When several methods are configured, they are
     combined with FastMCP's `MultiAuth` in the order shared token, tokens file, JWT. They are passed as
     `FastMCP(auth=...)` only for `http` and `sse`.
   - *Alternative:* `StaticTokenVerifier`. It uses a dict lookup and is flagged not for production.
   - *Alternative:* built-in OAuth with an authorization server. That is a larger change, and agent support for OAuth
     against company identity providers varies. Validating tokens covers both single sign-on through a gateway and
     agents that obtain tokens themselves.
   - *Alternative:* generating a random token and printing it at start, as Jupyter does. It was rejected because the
     token changes on every restart, which breaks saved client configs, and a log line is a worse place for a secret
     than an operator-chosen environment variable.

10. **Caller identity in tools and telemetry.**
    - `auth.caller_identity()` returns the verified `AccessToken.client_id`. Without authentication (stdio, a loopback
      server, or `--allow-unauthenticated`) it returns `anonymous`.
    - Tools read it; this change uses it only for telemetry. `record_operation` sets `enduser.id` on each `rf_mcp.*`
      span, following OpenTelemetry's semantic conventions.
    - The identity never includes the token. Tokens-file identities and JWT claims are names chosen by the operator
      or the identity provider. They are recorded only in spans, which go only where `--otel-endpoint` points.

3. **Fail closed on exposed executing servers.**
   - The refusal applies when the transport is `http` or `sse`, the bind host is not loopback (`127.0.0.0/8`, `::1`,
     `localhost`), `execution_mode` is not `client`, no authentication method is configured, and
     `--allow-unauthenticated` is not given.
   - A `--mode client` server without authentication starts. It logs a warning that all callers then share the
     identity `anonymous`, so state per developer is shared.
   - Then `main()` prints the reason and exits with code 2 before binding the port.
   - `auto` counts as executing even when it would resolve to client, because a call can still override `auto` to
     server (decision 4).

4. **Locking client mode.**
   - `resolved_mode(override)` returns `client` and ignores an override of `server` when `execution_mode == "client"`.
   - The tool layer raises a `ToolError` when `target="server"` is passed explicitly on such a server, so the agent
     sees why instead of silently getting a command.
   - `server` and `auto` keep the override. Asking a server for a command to run locally is harmless.

5. **Root confinement: `ServerConfig.confined` plus one checker.**
   - `confined` is true when the transport is `http` or `sse`.
   - The jail is `startup_root()`, computed once at start-up. `resolve_root(root)` raises `RootOutsideJail(ValueError)`
     when the resolved path is neither the jail nor inside it.
   - A helper `check_inside(root, value, name)` resolves a server-side path argument against the call's root and raises
     the same error naming `name`.
     - The tool functions call it for each path argument the proposal lists. It is not called in client mode, where the
       paths belong to the client.
     - `merge_inputs`, `variable_files` and file breakpoints (`file.robot:line`) are checked per item. A breakpoint
       without a `:line` suffix is a keyword name and is not checked.
   - `ClientRoots` drops MCP roots outside the jail when `confined`, then falls back to the startup root.
   - Symlinks are resolved before the check (`Path.resolve()`), so a link inside the root that points out of it is
     rejected.
   - *Alternative:* checking only `root`. Then `extract_dir="../../x"` and `save_path` would still write outside the
     root, and these are exactly the writes that do not need a test run.

6. **Sync limits are constants checked before any write.**
   - `sync_inline_files` counts the entries and sums `len(content.encode())` first, and raises when the count is over 200
     or the total over 5 MB.
   - It also checks every path before writing the first file, so a bad entry leaves nothing half-written. Today it
     writes the files one by one and can stop midway.
   - *Alternative:* configurable limits. Not needed yet; a constant is easy to raise later.

7. **Bounded read.** `read_project_files` opens each file and reads `remaining * 4 + 4` bytes at most, which covers a
   full UTF-8 code point per character. It decodes with `errors="replace"` and marks the file truncated when more
   remains. The "binary" check stays on the first 4 KiB.

8. **VNC.**
   - `supervisord.conf` starts x11vnc through a small wrapper. When `VNC_PASSWORD` is empty, the wrapper logs the reason
     and exits 0 without restarting, so supervisord does not loop.
   - Otherwise it runs `x11vnc -storepasswd` into a file under `/tmp` and then `-rfbauth`. websockify only proxies to
     x11vnc, so noVNC inherits the password prompt.

9. **`init --token-env`.**
   - Claude Code `.mcp.json` and user entries: `"headers": {"Authorization": "Bearer ${NAME}"}`. Claude Code expands
     environment variables in `.mcp.json`.
   - Codex `config.toml`: `bearer_token_env_var = "NAME"`.
   - VS Code, Copilot, OpenCode and agy: the support for references to environment variables is checked during the apply
     against each agent's current docs. Where it is not supported, `init` prints the header to add and writes no token.

## Risks / Trade-offs

- **Existing HTTP and Docker users break on upgrade:** a server without a token exits, and clients get 401.
  → The start-up error and the release notes give the exact fix. The opt-out flag keeps proxy setups running.
- **Strict Host checking rejects valid names**, such as service names and proxies that rewrite Host.
  → The 421 response is visible, the docs name `--allowed-host`, and `RF_MCP_ALLOWED_HOSTS=*` is a documented escape
  hatch.
- **Confinement cannot stop code execution inside the root.** → Stated as a non-goal and documented. Authentication is
  the boundary.
- **The `rf_results` annotation change** makes clients that auto-approve read-only tools prompt for every
  `rf_results` call. → An accepted cost; it reflects what the tool does. Splitting merge out into its own tool would be
  a larger API change.
- **The token in `RF_MCP_TOKEN` is visible in the process environment** of the server's host. → Acceptable for a
  single-user runner. `--token-file` is offered for orchestrators, and the tokens file accepts SHA-256 hashes.
- **A leaked personal token works until it is removed from the tokens file**, and the server must be restarted for
  that. → Documented, as is JWT for companies that need expiry and revocation.
- **JWT setups depend on the identity provider and on how the agent gets its token.** → rf-mcp only validates. The
  docs show a gateway setup and a setup where the token comes from an environment variable. An agent's own OAuth
  support is an open question.

## Migration Plan

1. Release notes under "Breaking (HTTP only)" give the settings: `RF_MCP_TOKEN` for a single user, `--tokens-file`
   or the JWT options for a central server, `--allowed-host` and `--allow-unauthenticated`.
2. The Docker docs show `-e RF_MCP_TOKEN=...` and `-e VNC_PASSWORD=...`, and `rf-mcp init --url ... --token-env
   RF_MCP_TOKEN`.
3. **Rollback:** pin the previous version, or start with `--allow-unauthenticated --allowed-host '*'`, which restores
   the old exposure apart from the root jail and the client-mode lock.

## Open Questions

Both were answered during the apply (2026-12-12, against each agent's docs):

- **References to an environment variable in headers:**
  - Claude Code `.mcp.json` and user entries expand `${NAME}`;
  - OpenCode expands `{env:NAME}`;
  - Copilot CLI's `mcp-config.json` expands `${NAME}`;
  - Codex has `bearer_token_env_var`.
  VS Code's `.vscode/mcp.json` (`servers` format) shows only `${input:...}` in headers, and Antigravity documents no
  reference, so for those two `init` prints the header to add.
- **Agents signing in by themselves:** Claude Code, Codex, Copilot CLI and OpenCode support OAuth for MCP servers
  that advertise their authorization server. rf-mcp validates tokens only and publishes no protected-resource
  metadata, so with this change JWT setups use a token from an environment variable or a gateway. Publishing the
  metadata (FastMCP's `RemoteAuthProvider`) would let those agents sign in; that is a possible follow-up.
