# Tasks

## 1. Configuration

- [x] 1.1 Add the settings to `ServerConfig` and the argument parser:
  - `token` from `--token-file`, else `RF_MCP_TOKEN`, with whitespace stripped; never logged or echoed by `__repr__`;
  - `tokens_file` from `--tokens-file` / `RF_MCP_TOKENS_FILE`;
  - the JWT settings `--jwt-jwks-uri`, `--jwt-public-key`, `--jwt-issuer`, `--jwt-audience`,
    `--jwt-required-scope` (repeatable) and `--identity-claim` (default `sub`), each with an `RF_MCP_` variable;
  - `allow_unauthenticated` from `--allow-unauthenticated` / `RF_MCP_ALLOW_UNAUTHENTICATED`;
  - `allowed_hosts` and `allowed_origins`, each from a repeatable flag plus a comma-separated variable.
- [x] 1.2 Add `ServerConfig.confined` (true when the transport is http or sse). Compute the jail once from
  `startup_root()`.
- [x] 1.3 Make `resolve_root` raise `RootOutsideJail(ValueError)` when confined and the resolved root is outside the
  jail. Add `check_inside(root, value, name)` for server-side path arguments; it resolves symlinks and accepts
  absolute paths inside the root.
- [x] 1.4 Make `resolved_mode(override)` ignore `server` when `execution_mode == "client"`.
- [x] 1.5 Unit tests in `tests/test_config.py`:
  - token precedence and stripping;
  - allowed hosts and origins parsing;
  - jail accept and reject, including a sub-project, `..` and a symlink pointing out;
  - the client-mode lock.

## 2. HTTP guard, authentication and start-up refusal

- [x] 2.1 Add `src/robotmcp/auth.py`:
  - a shared-token verifier (identity `shared`) and a tokens-file verifier, both `TokenVerifier` subclasses that
    compare with `hmac.compare_digest` against every entry, hashed entries by the token's SHA-256;
  - the tokens-file parser: `<identity> <token>` or `<identity> sha256:<hex>`, blank lines and `#` comments skipped,
    a duplicate identity or a malformed line rejected with its line number;
  - a `JWTVerifier` built from the JWT settings, whose `AccessToken.client_id` is set from `--identity-claim`, and
    which rejects a token without that claim;
  - `build_auth(cfg)`: none, one verifier, or `MultiAuth` over the configured ones in the order shared token, tokens
    file, JWT;
  - `caller_identity()`: the verified `client_id`, or `anonymous` without an access token.
  Pass `build_auth(cfg)` as `FastMCP(auth=...)` from `create_server` only for http and sse.
- [x] 2.2 In `entry.py`, pass `host_origin_protection=True`, `allowed_hosts` and `allowed_origins` to `server.run`
  for http and sse.
- [x] 2.3 In `entry.py`, refuse to start (exit 2, message naming `RF_MCP_TOKEN`, `--tokens-file`, the JWT options
  and `--allow-unauthenticated`) for a non-loopback bind in a mode other than `client`, without an authentication
  method and without the opt-out. Log a warning when the opt-out is used, and when a client-mode server on a
  non-loopback bind starts without authentication (all callers are `anonymous`).
- [x] 2.3a Set `enduser.id` from `caller_identity()` in `record_operation` (`telemetry.py`) for every `rf_mcp.*`
  span.
- [x] 2.4 Integration tests that start the HTTP app in-process (Starlette test client or uvicorn on a free port):
  - foreign `Origin` gets 403;
  - foreign `Host` gets 421;
  - an `--allowed-host` value is accepted;
  - a missing or wrong token gets 401 and no tool runs;
  - the right token works;
  - a request without `Origin` passes;
  - tokens file: a plain and a `sha256:` entry each authenticate and give their identity; an unknown token gets 401;
    a duplicate identity and a malformed line stop the start with the line number;
  - JWT: a test key pair and a local JWKS (or `--jwt-public-key`); a valid token works and carries the
    `--identity-claim` value; a wrong issuer, wrong audience, expired token, or missing claim gets 401;
  - shared token and tokens file together: both are accepted, each with its own identity;
  - no token value appears in logs, responses or the span exporter's output (in-memory exporter);
  - `enduser.id` on the `rf_mcp.run` span matches the caller.
- [x] 2.5 Tests for the start-up refusal:
  - `0.0.0.0` in server or auto mode without a token exits 2;
  - the same start with the opt-out starts;
  - `--mode client` starts without a token and logs the `anonymous` warning;
  - a `127.0.0.1` bind starts without a token;
  - `0.0.0.0` in server mode with only a tokens file, or only JWT settings, starts.

## 3. Client-mode lock and root confinement in the tools

- [x] 3.1 In `server.py`, raise a `ToolError` when `target="server"` reaches a `--mode client` server, for all
  tools that take `target`.
- [x] 3.2 In `server.py`, turn `RootOutsideJail` into a `ToolError` that names `root` and the startup root.
- [x] 3.3 In server mode, call `check_inside` for the path arguments of each tool:
  - `rf_discover`, `rf_analyze`, `rf_run`, `rf_debug`: `paths`;
  - `rf_run`: `outputdir`, `output` and `rerunfailed`;
  - `rf_results`: `output_path`, `baseline`, `merge_inputs` and `extract_dir`;
  - `rf_repl`: `save_path`, `source` and `variable_files`;
  - `rf_debug`: file breakpoints;
  - `rf_doc`: a `library` given as a `.py` or `.resource` path.
- [x] 3.4 In `client_roots.py`, ignore MCP roots outside the jail when confined.
- [x] 3.5 Tests in `tests/test_server_tools.py`:
  - each argument above outside the root fails, names the argument, and starts no process;
  - the same calls over stdio are unchanged;
  - `target="server"` on a client-mode server fails;
  - `target="client"` on a server-mode server still returns a command.

## 4. Sync limits, bounded read and annotation

- [x] 4.1 In `sync_inline_files`, validate every entry and the limits (200 files, 5 MB) before writing any file.
  Raise with the limit in the message.
- [x] 4.2 In `read_project_files`, read at most `remaining * 4 + 4` bytes per file and mark a cut file as
  `truncated`.
- [x] 4.3 Annotate `rf_results` with `WRITES_FILES` instead of `READ_ONLY`.
- [x] 4.4 Tests:
  - 201 files and 6 MB each fail with nothing written;
  - a mixed valid and invalid batch writes nothing;
  - a 50 MB generated file is read bounded (check the bytes read, not the memory);
  - the `tools/list` annotations of `rf_results`.

## 5. Docker and onboarding

- [x] 5.1 Docker:
  - x11vnc wrapper: exit cleanly with a log line when `VNC_PASSWORD` is empty, otherwise `-storepasswd` and
    `-rfbauth`;
  - wire the wrapper into `supervisord.conf`;
  - document `RF_MCP_TOKEN` and `VNC_PASSWORD` in both Dockerfiles.
- [x] 5.2 Build the VNC image locally, or in CI `docker-publish` on a PR:
  - without a password: port 5900 refuses viewer sessions;
  - with a password: a VNC handshake asks for authentication;
  - the MCP endpoint returns 401 without the token.
- [x] 5.3 Add `--token-env NAME` to `rf-mcp init`:
  - write the reference for Claude Code (`headers` with `${NAME}`) and Codex (`bearer_token_env_var`);
  - check VS Code, Copilot, OpenCode and agy against their current docs, and write the reference where supported,
    otherwise print the header;
  - never write a token value.
- [x] 5.4 Tests in `tests/test_init_scopes.py` and `tests/test_onboarding_cli.py` for the written entries and for
  the printed instructions.

## 6. Documentation and verification

- [x] 6.1 Add a security section to `docs/CONFIGURATION.md`:
  - the three authentication methods and when to use each: shared token (one user or pipeline), tokens file
    (central server without single sign-on), JWT (single sign-on, with a gateway or an agent that obtains the
    token); how to add and revoke a developer in the tokens file (edit, restart);
  - allowed hosts and origins, the opt-out, the root confinement;
  - that the caller identity is recorded in spans (`enduser.id`), and that a server-mode runner's session list and
    `stop_scope='all'` are still shared between authenticated clients;
  - that a `.robot` file can run any code, so the token is the boundary.
- [x] 6.2 Update the README remote examples, `docs/DOCKER.md` and `docs/GETTING_STARTED.md`:
  - add the token to every `--host 0.0.0.0` example;
  - add `--token-env` to every `init --url` example;
  - add a central-server example with `--mode client --tokens-file`.
- [x] 6.2a Check, against each agent's current docs, which agents can sign in to a remote MCP server with a company
  identity provider on their own. Record the result per agent in `docs/CONFIGURATION.md` (the agent's own sign-in, a
  token from an environment variable, or a gateway).
- [x] 6.3 Add a "Breaking (HTTP only)" entry to the release notes or changelog, with the migration steps from
  `design.md`.
- [x] 6.4 Run the full test suite, `ruff` and `mypy src`.
- [x] 6.5 Live check:
  - start `rf-mcp --mode server --transport http --host 0.0.0.0` with a token;
  - repeat the review's probes (foreign Origin and Host, no token, `root="C:/Windows"` read, `target="server"` on a
    client-mode server) and confirm each is refused;
  - confirm that an authenticated `rf_run` in the root works.
