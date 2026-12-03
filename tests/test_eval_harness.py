"""rf-bdd-routing 4.1: the evaluation harness retries rate limits and empty replies, and takes --max-tokens."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "experiments" / "library-aware-skills-eval" / "harness.py"


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    spec = importlib.util.spec_from_file_location("eval_harness", HARNESS)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)  # dataclasses look their module up
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    return module


class FakeOpener:
    """`urllib.request.urlopen` answering from a queue: an `HTTPError` code or a reply body."""

    def __init__(self, *answers: int | dict[str, Any]) -> None:
        self.answers = list(answers)
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, req, timeout: float = 0):
        self.bodies.append(json.loads(req.data))
        answer = self.answers.pop(0)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(req.full_url, answer, "error", {"Retry-After": "1"}, io.BytesIO(b"{}"))
        return io.BytesIO(json.dumps(answer).encode("utf-8"))


def _reply(content: str = "", calls: list[dict[str, Any]] | None = None, finish: str = "stop",
           cost: float = 0.001) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost": cost}}


_ENV = {"OPENROUTER_API_KEY": "test-key", "OPENROUTER_BASE_URL": "http://openrouter.invalid/api/v1"}


def test_chat_retries_a_rate_limit(harness, monkeypatch: pytest.MonkeyPatch) -> None:
    pauses: list[float] = []
    monkeypatch.setattr(harness.time, "sleep", pauses.append)
    opener = FakeOpener(429, _reply("hello"))
    monkeypatch.setattr(harness.urllib.request, "urlopen", opener)
    out = harness.chat(_ENV, {"model": "m", "messages": []})
    assert out["choices"][0]["message"]["content"] == "hello"
    assert len(opener.bodies) == 2
    assert pauses and pauses[0] >= harness.RATE_LIMIT_PAUSE


class FakeClient:
    async def list_tools(self) -> list[Any]:
        return []


async def test_an_empty_reply_is_asked_again(harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "spec.md").write_text("the spec", encoding="utf-8")
    read = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "spec.md"}'}}
    opener = FakeOpener(_reply(finish="length"), _reply(calls=[read]), _reply("done"))
    monkeypatch.setattr(harness.urllib.request, "urlopen", opener)
    run = harness.Run("m", "t", "A", 0)
    transcript: list[dict[str, Any]] = []
    await harness.agent_loop(_ENV, FakeClient(), "instructions", "prompt", run, 10, transcript, tmp_path,
                             max_tokens=1234)
    assert run.stop == "done" and run.tool_calls == 1
    assert run.empty_replies == ["length"]
    assert run.turns == 3 and run.prompt_tokens == 30 and run.cost == pytest.approx(0.003)
    assert {b["max_tokens"] for b in opener.bodies} == {1234}
    assert len(opener.bodies[1]["messages"]) == 2  # the empty reply is not part of the conversation
    assert {"tool": "read_file", "result": "the spec"} in transcript


async def test_empty_replies_stop_after_three_retries(harness, monkeypatch: pytest.MonkeyPatch,
                                                      tmp_path: Path) -> None:
    monkeypatch.setattr(harness.urllib.request, "urlopen", FakeOpener(*[_reply(finish="length")] * 4))
    run = harness.Run("m", "t", "A", 0)
    await harness.agent_loop(_ENV, FakeClient(), "i", "p", run, 10, [], tmp_path)
    assert run.empty_replies == ["length"] * 3 and run.stop == "done" and run.turns == 4


def test_help_lists_max_tokens() -> None:
    out = subprocess.run([sys.executable, str(HARNESS), "--help"], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "--max-tokens" in out.stdout
