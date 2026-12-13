"""HTTP security of rf-mcp: Host/Origin checks, bearer authentication with identities, start-up refusal."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from fastmcp.utilities.tests import asgi_server
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from robotmcp import entry, telemetry
from robotmcp.auth import TokensFileError, parse_tokens_file
from robotmcp.config import ServerConfig
from robotmcp.server import create_server

INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "robot.toml").write_text('paths = ["tests"]\n', encoding="utf-8")
    return root


def _cfg(root: Path, *argv: str, env: dict[str, str] | None = None) -> ServerConfig:
    return ServerConfig.from_env_and_args(argv=["--transport", "http", "--root", str(root), *argv], env=env or {})


def _serve(cfg: ServerConfig, **kwargs):
    kwargs.setdefault("host_origin_protection", True)
    kwargs.setdefault("allowed_hosts", cfg.allowed_hosts)
    kwargs.setdefault("allowed_origins", cfg.allowed_origins)
    return asgi_server(create_server(cfg), **kwargs)


async def _post_init(server, headers: dict[str, str] | None = None):
    async with server.http_client() as http:
        return await http.post("/mcp", headers={**HEADERS, **(headers or {})}, content=json.dumps(INIT))


# --- Host and Origin ---


async def test_foreign_origin_is_rejected(tmp_path: Path) -> None:
    async with _serve(_cfg(_project(tmp_path))) as server:
        response = await _post_init(server, {"Origin": "http://evil.example"})
    assert response.status_code == 403


async def test_rebinding_host_is_rejected(tmp_path: Path) -> None:
    async with _serve(_cfg(_project(tmp_path))) as server:
        response = await _post_init(server, {"Host": "attacker.example:8000"})
    assert response.status_code == 421


async def test_configured_host_is_accepted(tmp_path: Path) -> None:
    cfg = _cfg(_project(tmp_path), "--allowed-host", "test-runner", env={"RF_MCP_TOKEN": "t0"})
    async with _serve(cfg) as server:
        response = await _post_init(server, {"Host": "test-runner:8000", "Authorization": "Bearer t0"})
    assert response.status_code == 200


async def test_request_without_origin_passes(tmp_path: Path) -> None:
    async with _serve(_cfg(_project(tmp_path))) as server:
        response = await _post_init(server)
    assert response.status_code == 200


# --- authentication ---


async def test_missing_or_wrong_token_gets_401(tmp_path: Path) -> None:
    async with _serve(_cfg(_project(tmp_path), env={"RF_MCP_TOKEN": "s3cret"})) as server:
        assert (await _post_init(server)).status_code == 401
        assert (await _post_init(server, {"Authorization": "Bearer nope"})).status_code == 401
        assert (await _post_init(server, {"Authorization": "Bearer s3cret"})).status_code == 200


async def test_no_tool_runs_without_token(tmp_path: Path) -> None:
    async with _serve(_cfg(_project(tmp_path), env={"RF_MCP_TOKEN": "s3cret"})) as server:
        with pytest.raises(Exception):
            async with server.client() as client:
                await client.call_tool("rf_diagnose", {"error_text": "x"})


def _tokens_file(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "tokens"
    path.write_text(text, encoding="utf-8")
    return path


def _span_exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry, "get_tracer", lambda: provider.get_tracer("rf-mcp"))
    return exporter


async def test_tokens_file_identities_reach_spans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = _span_exporter(monkeypatch)
    digest = hashlib.sha256(b"t1").hexdigest()
    tokens = _tokens_file(tmp_path, f"# team\nalice sha256:{digest}\n\nbob t2\n")
    async with _serve(_cfg(_project(tmp_path), "--tokens-file", str(tokens))) as server:
        for token in ("t1", "t2"):
            async with server.client(auth=token) as client:
                await client.call_tool("rf_diagnose", {"error_text": "Element not found"})
        assert (await _post_init(server, {"Authorization": "Bearer t3"})).status_code == 401
    spans = [s for s in exporter.get_finished_spans() if s.name == "rf_mcp.diagnose"]
    assert [s.attributes["enduser.id"] for s in spans] == ["alice", "bob"]
    dumped = json.dumps([dict(s.attributes) for s in exporter.get_finished_spans()], default=str)
    assert "t1" not in dumped.replace(digest, "") and "Bearer" not in dumped


async def test_shared_token_and_tokens_file_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = _span_exporter(monkeypatch)
    tokens = _tokens_file(tmp_path, "alice t1\n")
    cfg = _cfg(_project(tmp_path), "--tokens-file", str(tokens), env={"RF_MCP_TOKEN": "s0"})
    async with _serve(cfg) as server:
        for token in ("s0", "t1"):
            async with server.client(auth=token) as client:
                await client.call_tool("rf_diagnose", {"error_text": "x"})
    ids = [s.attributes["enduser.id"] for s in exporter.get_finished_spans() if s.name == "rf_mcp.diagnose"]
    assert ids == ["shared", "alice"]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("alice t1\nalice t2\n", r"tokens:2: duplicate identity 'alice' \(first on line 1\)"),
        ("alice\n", r"tokens:1: expected"),
        ("shared t1\n", r"tokens:1: the identity 'shared' is reserved"),
        ("# nothing\n", r"no tokens"),
    ],
)
def test_bad_tokens_file(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(TokensFileError, match=match):
        parse_tokens_file(_tokens_file(tmp_path, text))


def test_bad_tokens_file_stops_the_start(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tokens = _tokens_file(tmp_path, "alice t1\nalice t2\n")
    code = entry.main(["--transport", "http", "--root", str(_project(tmp_path)), "--tokens-file", str(tokens)])
    assert code == 2
    assert "duplicate identity 'alice'" in capsys.readouterr().err


@pytest.fixture(scope="module")
def key_pair() -> RSAKeyPair:
    return RSAKeyPair.generate()


def _jwt_cfg(tmp_path: Path, key_pair: RSAKeyPair, *argv: str) -> ServerConfig:
    return _cfg(
        _project(tmp_path),
        "--jwt-public-key",
        key_pair.public_key,
        "--jwt-issuer",
        "https://idp.example",
        "--jwt-audience",
        "rf-mcp",
        *argv,
    )


async def test_jwt_identity_from_claim(tmp_path: Path, key_pair: RSAKeyPair, monkeypatch: pytest.MonkeyPatch) -> None:
    exporter = _span_exporter(monkeypatch)
    cfg = _jwt_cfg(tmp_path, key_pair, "--identity-claim", "preferred_username")
    token = key_pair.create_token(
        subject="u-123",
        issuer="https://idp.example",
        audience="rf-mcp",
        additional_claims={"preferred_username": "a.miller"},
    )
    async with _serve(cfg) as server:
        async with server.client(auth=token) as client:
            await client.call_tool("rf_diagnose", {"error_text": "x"})
    ids = [s.attributes["enduser.id"] for s in exporter.get_finished_spans() if s.name == "rf_mcp.diagnose"]
    assert ids == ["a.miller"]


@pytest.mark.parametrize(
    "token_kwargs",
    [
        {"issuer": "https://other.example", "audience": "rf-mcp"},
        {"issuer": "https://idp.example", "audience": "other"},
        {"issuer": "https://idp.example", "audience": "rf-mcp", "expires_in_seconds": -60},
        {"issuer": "https://idp.example", "audience": "rf-mcp", "missing_claim": True},
    ],
    ids=["issuer", "audience", "expired", "no-claim"],
)
async def test_jwt_rejections(tmp_path: Path, key_pair: RSAKeyPair, token_kwargs: dict) -> None:
    missing = token_kwargs.pop("missing_claim", False)
    cfg = _jwt_cfg(tmp_path, key_pair, *(["--identity-claim", "preferred_username"] if missing else []))
    token = key_pair.create_token(subject="u-1", **token_kwargs)
    async with _serve(cfg) as server:
        assert (await _post_init(server, {"Authorization": f"Bearer {token}"})).status_code == 401


# --- start-up refusal ---


@pytest.mark.parametrize("mode", ["server", "auto"])
def test_exposed_executing_server_without_auth_exits(
    tmp_path: Path, mode: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("RF_MCP_TOKEN", "RF_MCP_TOKENS_FILE", "RF_MCP_JWT_JWKS_URI", "RF_MCP_ALLOW_UNAUTHENTICATED"):
        monkeypatch.delenv(var, raising=False)
    code = entry.main(["--transport", "http", "--host", "0.0.0.0", "--mode", mode, "--root", str(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    for name in ("RF_MCP_TOKEN", "--tokens-file", "--allow-unauthenticated"):
        assert name in err


def _start_cfg(tmp_path: Path, *argv: str) -> ServerConfig:
    return ServerConfig.from_env_and_args(argv=["--transport", "http", "--root", str(tmp_path), *argv], env={})


def test_opt_out_starts_with_warning(tmp_path: Path) -> None:
    cfg = _start_cfg(tmp_path, "--host", "0.0.0.0", "--mode", "server", "--allow-unauthenticated")
    assert entry.startup_refusal(cfg) is None
    assert "anyone who can reach" in entry.startup_warnings(cfg)[0]


def test_client_mode_starts_without_token_and_warns(tmp_path: Path) -> None:
    cfg = _start_cfg(tmp_path, "--host", "0.0.0.0", "--mode", "client")
    assert entry.startup_refusal(cfg) is None
    assert "'anonymous'" in entry.startup_warnings(cfg)[0]


def test_loopback_starts_without_token(tmp_path: Path) -> None:
    cfg = _start_cfg(tmp_path, "--host", "127.0.0.1", "--mode", "server")
    assert entry.startup_refusal(cfg) is None
    assert entry.startup_warnings(cfg) == []


@pytest.mark.parametrize("auth", [["--tokens-file", "tokens"], ["--jwt-jwks-uri", "https://idp.example/jwks"]])
def test_exposed_server_with_tokens_file_or_jwt_starts(tmp_path: Path, auth: list[str]) -> None:
    cfg = _start_cfg(tmp_path, "--host", "0.0.0.0", "--mode", "server", *auth)
    assert entry.startup_refusal(cfg) is None
    assert entry.startup_warnings(cfg) == []


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.5", "::1", "[::1]", "localhost"])
def test_is_loopback(host: str) -> None:
    assert entry.is_loopback(host)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "10.0.0.5", "runner"])
def test_is_not_loopback(host: str) -> None:
    assert not entry.is_loopback(host)


async def test_stdio_calls_are_anonymous(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fastmcp import Client

    exporter = _span_exporter(monkeypatch)
    cfg = ServerConfig.from_env_and_args(argv=["--root", str(_project(tmp_path))], env={})
    async with Client(create_server(cfg)) as client:
        await client.call_tool("rf_diagnose", {"error_text": "x"})
    ids = [s.attributes["enduser.id"] for s in exporter.get_finished_spans() if s.name == "rf_mcp.diagnose"]
    assert ids == ["anonymous"]
