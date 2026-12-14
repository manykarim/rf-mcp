# Docker images

Two images run rf-mcp as a remote test runner in server mode over streamable HTTP
(see [Execution modes](CONFIGURATION.md#execution-modes)):

| image | Dockerfile | contents | ports |
| --- | --- | --- | --- |
| `ghcr.io/manykarim/rf-mcp` | `docker/Dockerfile` | rf-mcp, robotcode, Browser (Playwright browsers), SeleniumLibrary with Chromium and Firefox, RequestsLibrary; headless | 8000 |
| `ghcr.io/manykarim/rf-mcp-vnc` | `docker/Dockerfile.vnc` | the same, plus an X display (Xvfb, fluxbox) you can watch over VNC or in the browser (noVNC) | 8000, 5900, 6080 |

Tags: `main` (latest commit on main), `<version>`, `<major>.<minor>`, `<major>` and `latest` (latest release).
Both images are built for `linux/amd64` and `linux/arm64`.

## Run

Mount the Robot Framework project (the folder with `robot.toml`) at `/workspace`:

```bash
export RF_MCP_TOKEN="$(openssl rand -hex 32)"   # once; the agent's entry refers to the same variable
docker run --rm --shm-size=1g -p 8000:8000 -e RF_MCP_TOKEN -v "$PWD:/workspace" ghcr.io/manykarim/rf-mcp
```

The server listens at `http://localhost:8000/mcp` and accepts only requests with `Authorization: Bearer
<RF_MCP_TOKEN>`. Without a token the container exits at start: the image binds `0.0.0.0` and can run code, so rf-mcp
refuses to listen unauthenticated. For a file-based secret use `-e RF_MCP_TOKEN_FILE=/run/secrets/rf-mcp-token`, for
personal tokens `-e RF_MCP_TOKENS_FILE=...`, and behind a proxy that authenticates `-e RF_MCP_ALLOW_UNAUTHENTICATED=1`
(see [Security of HTTP servers](CONFIGURATION.md#security-of-http-servers)). It runs as user `appuser` (uid 1000), which needs write
access to the mounted folder for results (`results/`, `output.xml`). On Linux, either own the folder by uid 1000
or start the container with `--user "$(id -u):$(id -g)"`.

Connect an agent:

```bash
rf-mcp init --agent claude --url http://localhost:8000/mcp --token-env RF_MCP_TOKEN --write
```

`init` writes the HTTP entry into the agent's configuration (here `.mcp.json`), with a header that refers to
`${RF_MCP_TOKEN}`; the token itself is never written. A container reached by a service name instead of `localhost`
(for example `http://test-runner:8000/mcp` in Compose) also needs `-e RF_MCP_ALLOWED_HOSTS=test-runner`. Any MCP client that speaks
streamable HTTP works the same way.

Without a mounted folder the agent can still work: it sends the files it changed with the `files` argument of
`rf_analyze`, `rf_run`, `rf_repl` and `rf_debug`, and the server writes them below `/workspace` before the call.

A call's paths must stay inside `/workspace`, and one call synchronizes at most 200 files and 5 MB. A `.robot` file
can still run any code inside the container, so treat the token like a password.

## What the server keeps

A runner keeps what the tests and the agent leave in `/workspace`, and rf-mcp does not delete it:

- **Files sent with `files`** stay below `/workspace` as they were written, credentials in variable files included.
- **Results** of `rf_run` (and of `rf_debug` with `keep_outputs`): `output.xml`, `log.html`, `report.html`,
  screenshots, `playwright-log.txt`. Robot Framework logs keyword arguments, so a value a test types is in
  `output.xml` and `log.html`: Browser's `Fill Text    id=password    ${PASSWORD}` logs the password. Use
  `Fill Secret` or `Type Secret` for secrets, and keep them out of `Log`.
- **`.robotcode_cache/`**, robotcode's analysis cache of the project.
- **While a session is open**, the browser's profile (cookies, local storage) and robotcode's session file are in `/tmp`.

Saved `rf_repl` and `rf_debug` output (`results/rf-mcp/`) is written only with `--output-files on`; it is off by
default on HTTP. With it on, stopping a session removes its folder, and the folders of sessions that ended without a
stop (idle timeout, a lost client, a crash) are removed when a session starts or stops, and at server start.

Without a mounted folder, `/workspace` is an anonymous volume. `docker run --rm` removes it with the container, and
`docker rm -v` removes a stopped container's. To keep nothing on disk at all, mount `/workspace` in memory:

```bash
docker run --rm --shm-size=1g -p 8000:8000 -e RF_MCP_TOKEN --tmpfs /workspace:uid=1000,mode=700 ghcr.io/manykarim/rf-mcp
```

For a server shared by several people, a [central server](CONFIGURATION.md#central-server) in client mode keeps no
project data: the agent runs robotcode on its own machine, the server never sees the files or the output, and the
`files` argument is ignored.

## Watch the browser (VNC image)

```bash
docker run --rm --shm-size=1g -p 8000:8000 -p 6080:6080 -p 5900:5900 -e RF_MCP_TOKEN -e VNC_PASSWORD \
  -v "$PWD:/workspace" ghcr.io/manykarim/rf-mcp-vnc
```

`--shm-size=1g` matters here: with Docker's default 64 MB of shared memory, Chromium opens headful pages but
fails to take screenshots (`Page.captureScreenshot: Unable to capture screenshot`).

Open `http://localhost:6080/vnc.html` (noVNC) or connect a VNC viewer to `localhost:5900`, and enter
`VNC_PASSWORD`. Without `VNC_PASSWORD` the container leaves VNC and noVNC off and logs why, because the display shows
the browser session, cookies included. Tests that
open a browser with `headless=False` show up on display `:99`. Supervisor runs Xvfb, fluxbox, x11vnc, noVNC and
rf-mcp; their logs are in `/var/log/supervisor/`.

## Build

```bash
docker build -f docker/Dockerfile -t rf-mcp .
docker build -f docker/Dockerfile.vnc -t rf-mcp-vnc .
```

rf-mcp runs robotcode with the image's Python, so the libraries your tests import must be installed in the image.
`RF_LIBRARIES` sets them (pip requirement strings, separated by spaces):

```bash
docker build -f docker/Dockerfile -t rf-mcp-api \
  --build-arg RF_LIBRARIES="robotframework-requests robotframework-jsonlibrary" .
```

`rfbrowser init` runs only when Browser is in the list. To add libraries to a published image instead, extend it:

```dockerfile
FROM ghcr.io/manykarim/rf-mcp
RUN uv pip install --python /app/.venv/bin/python robotframework-databaselibrary
```

The build fails unless `robotmcp --version` and `robotcode --version` succeed in the finished image and a REPL session starts and stops (robotcode keeps session files in `XDG_RUNTIME_DIR`, which the images set to `/tmp/runtime-appuser`).

## Server options

The entrypoint is
`robotmcp --transport http --host 0.0.0.0 --port 8000 --mode server --root /workspace`. `--root /workspace` pins
the project root, so the server does not look for one per call (see
[How the project root is found](CONFIGURATION.md#how-the-project-root-is-found)); robotcode runs in the image's own
environment, which holds the libraries. Further options can be appended, or set as environment variables (see
[CONFIGURATION.md](CONFIGURATION.md)):

```bash
docker run --rm -p 8000:8000 -v "$PWD:/workspace" -e RF_MCP_TOKEN -e RF_MCP_PROFILE=ci \
  -v /opt/team-skills:/skills -e RF_MCP_SKILLS_DIR=/skills ghcr.io/manykarim/rf-mcp
```

## Running in a local container

With a [central server](CONFIGURATION.md#central-server) in client mode, the agent can run the tests in a container on
its own machine instead of in the project environment. The container needs robotcode and the project's libraries,
but no rf-mcp. A minimal image:

```dockerfile
FROM python:3.12-slim
RUN pip install --no-cache-dir "robotcode[all]>=2.9.0.dev230" robotframework-requests
WORKDIR /work
```

Start it once and keep it running, with the project mounted at `/work`:

```bash
docker run -d --name rf-shop -v "$PWD:/work" -w /work <image> sleep infinity
```

or as a Compose service:

```yaml
services:
  rf-shop:
    image: <image>
    command: sleep infinity
    working_dir: /work
    volumes: [".:/work"]
```

Then ask the agent to pass `container="rf-shop"` to the rf-mcp tools. Each returned command becomes
`docker exec -e ROBOTCODE_FORCE_AI_AGENT=1 -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 -w /work rf-shop robotcode ...`;
the results land in the mounted folder. `podman:rf-shop` uses Podman. On Windows without Docker Desktop,
`wsl-docker:rf-shop` runs `wsl --exec docker exec ...`: `--exec` skips the Linux shell, which would expand `${x}`
in the arguments. A project mounted somewhere other than `/work` is named with `root` (a path inside the container) or
the server's `--container-root`.

The container must keep running between commands: a REPL or debug session lives inside it. With
`docker run --rm ...` per command, every session ends with its container, and the next `send` reports
`No session '<id>' is open`.
