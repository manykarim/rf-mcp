"""Bearer-token authentication for HTTP and SSE, with one identity per caller.

Three methods, each giving the caller an identity that tools read through `caller_identity()`:

- a shared token (`RF_MCP_TOKEN` / `--token-file`), identity `shared`;
- a tokens file (`--tokens-file`), one `<identity> <token>` or `<identity> sha256:<hex>` line per developer;
- JWTs from the company identity provider, identity from `--identity-claim` (default `sub`).

rf-mcp only validates tokens; obtaining them is left to the identity provider and the agent.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fastmcp.server.auth import AccessToken, AuthProvider, MultiAuth, TokenVerifier
from fastmcp.server.auth.providers.jwt import JWTVerifier

if TYPE_CHECKING:
    from robotmcp.config import ServerConfig

logger = logging.getLogger(__name__)

ANONYMOUS = "anonymous"
SHARED = "shared"
_IDENTITY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]*$")
_SHA256_RE = re.compile(r"^sha256:([0-9a-fA-F]{64})$")


class TokensFileError(ValueError):
    """A tokens file that cannot be used; the message names the file and line."""


@dataclass(frozen=True)
class _Entry:
    identity: str
    digest: bytes  # SHA-256 of the token


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode("utf-8")).digest()


def parse_tokens_file(path: Path) -> list[_Entry]:
    """Read `<identity> <token>` / `<identity> sha256:<hex>` lines; blank lines and `#` comments are skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TokensFileError(f"cannot read the tokens file {path}: {exc.strerror or exc}") from exc
    entries: list[_Entry] = []
    seen: dict[str, int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) != 2 or not _IDENTITY_RE.match(parts[0]):
            raise TokensFileError(
                f"{path}:{number}: expected '<identity> <token>' or '<identity> sha256:<hex>' "
                "(identity: letters, digits, . _ @ + -)"
            )
        identity, secret = parts
        if identity in (ANONYMOUS, SHARED):
            raise TokensFileError(f"{path}:{number}: the identity '{identity}' is reserved")
        if identity in seen:
            raise TokensFileError(f"{path}:{number}: duplicate identity '{identity}' (first on line {seen[identity]})")
        seen[identity] = number
        hashed = _SHA256_RE.match(secret)
        entries.append(_Entry(identity, bytes.fromhex(hashed.group(1)) if hashed else _digest(secret)))
    if not entries:
        raise TokensFileError(f"{path}: no tokens")
    return entries


class StaticTokensVerifier(TokenVerifier):
    """Check a bearer token against fixed entries in constant time, comparing every entry."""

    def __init__(self, entries: list[_Entry]) -> None:
        super().__init__()
        self._entries = entries

    async def verify_token(self, token: str) -> AccessToken | None:
        presented = _digest(token)
        match: str | None = None
        for entry in self._entries:  # no early exit: the time does not reveal which entry matched
            if hmac.compare_digest(presented, entry.digest) and match is None:
                match = entry.identity
        if match is None:
            return None
        return AccessToken(token=token, client_id=match, scopes=[], subject=match)


class IdentityJWTVerifier(JWTVerifier):
    """A JWTVerifier whose `client_id` is the configured identity claim; a token without it is rejected."""

    def __init__(self, *, identity_claim: str = "sub", **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._identity_claim = identity_claim

    async def load_access_token(self, token: str) -> AccessToken | None:
        access = await super().load_access_token(token)
        if access is None:
            return None
        identity = access.claims.get(self._identity_claim)
        if not isinstance(identity, str) or not identity.strip():
            logger.info("JWT rejected: no '%s' claim to use as the caller identity", self._identity_claim)
            return None
        return access.model_copy(update={"client_id": identity.strip()})


def build_auth(cfg: ServerConfig) -> AuthProvider | None:
    """The configured verifiers: none, one, or `MultiAuth` in the order shared token, tokens file, JWT."""
    verifiers: dict[str, TokenVerifier] = {}
    if cfg.token:
        verifiers["shared-token"] = StaticTokensVerifier([_Entry(SHARED, _digest(cfg.token))])
    if cfg.tokens_file is not None:
        verifiers["tokens-file"] = StaticTokensVerifier(parse_tokens_file(cfg.tokens_file))
    if cfg.jwt_jwks_uri or cfg.jwt_public_key:
        verifiers["jwt"] = IdentityJWTVerifier(
            identity_claim=cfg.identity_claim,
            jwks_uri=cfg.jwt_jwks_uri,
            public_key=cfg.jwt_public_key,
            issuer=cfg.jwt_issuer,
            audience=cfg.jwt_audience,
            required_scopes=cfg.jwt_required_scopes or None,
        )
    if not verifiers:
        return None
    if len(verifiers) == 1:
        return next(iter(verifiers.values()))
    return MultiAuth(verifiers=verifiers)


def caller_identity() -> str:
    """The verified caller's identity, or `anonymous` without authentication (stdio, loopback, opt-out)."""
    try:
        from fastmcp.server.dependencies import get_access_token

        access = get_access_token()
    except Exception:
        return ANONYMOUS
    if access is None:
        return ANONYMOUS
    # MultiAuth qualifies client_id with its source; the identity is the verifier's own client_id.
    return getattr(access, "original_client_id", None) or access.client_id or ANONYMOUS
