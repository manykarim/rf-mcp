# Spec Delta

## ADDED Requirements

### Requirement: Client-mode commands use the project environment and never install
Every client-mode response that carries a command SHALL instruct the agent to run it with the project's robotcode: on
PATH, in the project's virtual environment (`.venv/bin/robotcode`, `.venv\Scripts\robotcode.exe`) or through
`uv run robotcode`. The instruction SHALL forbid installing or upgrading packages, and SHALL say to stop and tell the
user when robotcode is missing or older than the supported minimum.

#### Scenario: robotcode not on PATH
- **WHEN** an agent gets a client-mode `rf_repl` start command and its shell reports `robotcode: command not found`
- **THEN** the response it already has tells it to try the project's `.venv` and `uv run robotcode`, and not to run `pip install` or any other installer

#### Scenario: robotcode too old
- **WHEN** the agent reports a send whose output says `No such command 'session'`
- **THEN** the hints say the project's robotcode is older than 2.9.0.dev230 and that the user must update the project environment

### Requirement: Client-mode commands can run in a running container
The tools that return client-mode commands SHALL accept a `container` argument naming a running container, with an
optional `podman:` or `wsl-docker:` prefix. The command SHALL then run robotcode through `exec` in that container, in
the `--container-root` folder (default `/work`), with the robotcode environment variables passed as `-e` options and
Robot Framework variables protected from both the client shell and the container. A server-mode call with `container`
SHALL fail with an error.

#### Scenario: Run in a local Docker container
- **WHEN** an agent on bash calls `rf_run` in client mode with `container="rf-shop"` and `by_longname=["Shop.Checkout"]`
- **THEN** the command is `docker exec -e ROBOTCODE_FORCE_AI_AGENT=1 -e PYTHONUTF8=1 -e PYTHONIOENCODING=utf-8 -w /work rf-shop robotcode robot -bl 'Shop.Checkout'` or equivalent, with no shell environment prefix

#### Scenario: REPL session kept across docker exec
- **WHEN** an agent runs the client-mode `rf_repl` start, two sends (`${x}=  Evaluate  secrets.token_hex(4)  modules=secrets`, then `${y}=  Evaluate  '${x}'[::-1]`) and stop with `container="rf-shop"` on a running container
- **THEN** the second send prints `${y}` equal to `${x}` reversed

#### Scenario: Docker in WSL from PowerShell
- **WHEN** an agent on PowerShell calls `rf_repl` with `container="wsl-docker:rf-shop"` and a statement containing `${x}`
- **THEN** the command starts with `wsl --exec docker exec` and `${x}` reaches robotcode unexpanded

#### Scenario: Container in server mode
- **WHEN** a server-mode call passes `container`
- **THEN** the call fails with an error saying `container` applies to client mode only

### Requirement: Client-mode sessions are stopped after use
The client-mode response to an `rf_repl` or `rf_debug` `start` SHALL instruct the agent to stop the session with
`action='stop'` when its work is done, including after a failure.

#### Scenario: Start instruction names the stop
- **WHEN** an agent calls `rf_debug action='start'` in client mode
- **THEN** the instruction says to call `rf_debug action='stop'` with the session id when done

### Requirement: The debug fallback needs a closed session
The client-mode `rf_debug` start instruction SHALL allow the one-shot `fallback_command` only after the start failed
with `Can't create the files of the session`, or a command for that session reported `No session '<id>' is open`. It
SHALL name `robotcode session list` to check a session before giving up on it.

#### Scenario: Fallback only after a closed session is shown
- **WHEN** an agent in `client` mode gets the `rf_debug` start response
- **THEN** its instruction names the two error texts that allow the fallback, and says to check with `robotcode session list` first when the start returned a session id
