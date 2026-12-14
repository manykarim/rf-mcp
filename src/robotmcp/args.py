"""Tolerant tool argument types for weak models (legacy ADR-010 pattern).

The aliases only add a `BeforeValidator`, so the published JSON schema stays the
plain `array` / `enum` while the server also accepts what weak models send.
"""

from __future__ import annotations

import ast
import copy
import json
from collections.abc import Sequence
from typing import Annotated, Any, Literal, get_args

from fastmcp.server.middleware import Middleware, MiddlewareContext
from fastmcp.server.transforms import GetToolNext, Transform, VersionSpec
from fastmcp.tools import Tool
from pydantic import BeforeValidator, GetCoreSchemaHandler
from pydantic_core import core_schema


def _python_literal(text: str) -> Any:
    """`['Tests.A']` as Python writes it (2026-11-09 Qwen3-Coder: `by_longname="['Tests.Web.Saucedemo.Login']"` became
    one `-bl` with brackets and quotes, and robot found no tests)."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def coerce_list(value: Any) -> Any:
    """Turn a JSON array string, a comma-separated string or a single string into a list."""
    if value is None or isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = _python_literal(text)
            if isinstance(parsed, list):
                return [str(item) for item in parsed]
        if "," in text:
            return [part.strip() for part in text.split(",") if part.strip()]
        return [text]
    return value


def coerce_dict(value: Any) -> Any:
    """Turn a JSON object string into a dict."""
    if isinstance(value, str) and value.strip().startswith("{"):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return parsed if isinstance(parsed, dict) else value
    return value


def _case_insensitive(choices: tuple[str, ...]):
    lookup = {c.lower(): c for c in choices}

    def _coerce(value: Any) -> Any:
        if isinstance(value, str):
            return lookup.get(value.strip().lower(), value)
        return value

    return _coerce


class CaseInsensitive:
    """`Annotated[Literal[...], CaseInsensitive()]`: the literal's values match case-insensitively.

    The published JSON schema stays the plain enum; type checkers see the plain `Literal`.
    """

    def __get_pydantic_core_schema__(self, source: Any, handler: GetCoreSchemaHandler) -> core_schema.CoreSchema:
        return core_schema.no_info_before_validator_function(_case_insensitive(get_args(source)), handler(source))


StrList = Annotated[list[str], BeforeValidator(coerce_list)]
StrDict = Annotated[dict[str, str], BeforeValidator(coerce_dict)]
Target = Annotated[Literal["server", "client"], CaseInsensitive()]
Shell = Annotated[Literal["powershell", "bash"], CaseInsensitive()]


# Parameter names weak models sent instead of the published one (2026-11-07 Codex/GPT-5.6-Luna:
# `rf_results(path="results/x.xml")` failed with `unexpected_keyword_argument` and the agent gave up on the run).
# 2026-12-14 parity runs (Gemini 4 Hydrogen, gpt-6-luna): `rf_repl(input=...)`, `rf_repl(code=...)` and
# `rf_doc(patterns=[...])` failed validation; `rf_debug` takes the REPL's `statement` the same way.
ARGUMENT_ALIASES: dict[str, dict[str, str]] = {
    "rf_results": {"path": "output_path", "result_file": "output_path", "output_file": "output_path"},
    "rf_repl": {"code": "statement", "input": "statement"},
    "rf_debug": {"statement": "command", "code": "command"},
    "rf_doc": {"patterns": "pattern"},
}

# Arguments that are no longer published but that agents still send; they are dropped before validation.
# `output` (concise|full) of the session tools: in the repl-web-exploration E1 runs small agents set `output="full"`
# before seeing any output (167 of 356 sends); large output now goes to files (repl-output-files).
RETIRED_ARGUMENTS: dict[str, frozenset[str]] = {
    "rf_repl": frozenset({"output"}),
    "rf_debug": frozenset({"output"}),
}


# Empty values mean "not set" for every argument. Models behind Claude Code on OpenRouter send every optional
# argument, unset ones as "", [], {} or the text "[]" (2026-11-09: GPT-6-Luna `rf_analyze(shell="")` failed "Input
# should be 'powershell' or 'bash'"; Qwen3-Coder `files=""` and `output=[]` failed validation, `rerunfailed="[]"`
# became `--rerunfailed []`; DeepSeek sent `profile="[]"`).
EMPTY_TEXT = frozenset({"", "[]", "{}", "null"})


def is_unset(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip() in EMPTY_TEXT
    return isinstance(value, (list, dict)) and not value


class ArgumentAliases(Middleware):
    """Rename alias arguments to the published name before validation (only when the published one is absent), and
    drop retired arguments and arguments sent empty ("", "[]", "{}", "null", [] or {})."""

    async def on_call_tool(self, context: MiddlewareContext, call_next) -> Any:
        tool = getattr(context.message, "name", "")
        aliases = ARGUMENT_ALIASES.get(tool)
        args = getattr(context.message, "arguments", None)
        if isinstance(args, dict):
            for alias, name in (aliases or {}).items():
                if alias in args and name not in args:
                    args[name] = args.pop(alias)
            for name in [n for n, v in args.items() if is_unset(v) or n in RETIRED_ARGUMENTS.get(tool, ())]:
                del args[name]
        return await call_next(context)


_NULL = {"type": "null"}


def flatten_optional(schema: dict[str, Any]) -> dict[str, Any]:
    """Unwrap `anyOf: [{anyOf: [X, null], ...}, null]` into `anyOf: [X, null]`.

    Python 3.10's `get_type_hints` wraps every parameter that defaults to None in
    another Optional, so `Annotated[X | None, Field(...)] = None` publishes the
    nested form there (3.11+ does not). Small models then miss the enum and type.
    """
    props = schema.get("properties", {})
    for name, prop in props.items():
        branches = prop.get("anyOf")
        if not branches or len(branches) != 2 or _NULL not in branches:
            continue
        inner = branches[0] if branches[1] == _NULL else branches[1]
        if _NULL in inner.get("anyOf", []):
            props[name] = {**inner, **{k: v for k, v in prop.items() if k != "anyOf"}}
    return schema


def _plain_tool(tool: Tool) -> Tool:
    return tool.model_copy(update={"parameters": flatten_optional(copy.deepcopy(tool.parameters))})


class PlainOptionalSchemas(Transform):
    """Publish the same flat Optional schemas on every Python version (see `flatten_optional`)."""

    async def list_tools(self, tools: Sequence[Tool]) -> Sequence[Tool]:
        return [_plain_tool(t) for t in tools]

    async def get_tool(self, name: str, call_next: GetToolNext, *, version: VersionSpec | None = None) -> Tool | None:
        tool = await call_next(name, version=version)
        return _plain_tool(tool) if tool else None
