"""Does an agent on rf-mcp find and follow rf-bdd (robotframework-plugins 5.1.0) when given Gherkin to automate?

The arms differ only in the server instructions, given as the system prompt (see proposed.py):

- A: rf-mcp's instructions before rf-bdd-routing;
- B: A plus the broad row "Given/When/Then, Gherkin, acceptance criteria -> read skill://rf-bdd/SKILL.md first";
- C: rf-bdd-routing with the broad row;
- D: rf-bdd-routing without any rf-bdd row;
- E: rf-bdd-routing as implemented, with the narrow row "Gherkin or Given/When/Then given as input".

The tasks (--task): `bdd`, a Gherkin feature to automate; `plain`, the same rules as plain bullets; `ac`, a ticket
with "Acceptance criteria:" that asks for keyword-driven tests. The agent loop is the one of
experiments/library-aware-skills-eval/harness.py. Secrets come from the environment or the repository's .env and are
never printed or written to the results.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastmcp.client import Client

from robotmcp.config import ServerConfig
from robotmcp.server import create_server
from robotmcp.skills.provider import discover_skill_summaries, resolve_skill_roots

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location("harness", REPO / "experiments" / "library-aware-skills-eval" / "harness.py")
assert _spec and _spec.loader
H = importlib.util.module_from_spec(_spec)
sys.modules["harness"] = H  # dataclasses look their module up
_spec.loader.exec_module(H)

import proposed  # noqa: E402 - next to this file

FEATURE = """\
Feature: Book loans
  As a library member
  I want to borrow books
  So that I can read them at home

  Rule: A member can hold at most 3 books at a time

    Scenario: Borrowing a fourth book is refused
      Given Alice has 3 books on loan
      When Alice borrows "Dune"
      Then the loan is refused with "Loan limit reached"

    Scenario: Borrowing within the limit
      Given Alice has 2 books on loan
      When Alice borrows "Dune"
      Then Alice has 3 books on loan

  Rule: A late return costs 0.50 EUR per day after the 14-day loan period

    Scenario Outline: Late fee
      Given Alice borrowed "Dune" on <borrowed>
      When Alice returns "Dune" on <returned>
      Then Alice owes <fee> EUR

      Examples:
        | borrowed   | returned   | fee  |
        | 2026-11-01 | 2026-11-15 | 0.00 |
        | 2026-11-01 | 2026-11-16 | 0.50 |
        | 2026-11-01 | 2026-11-21 | 3.00 |
"""

_SUT = (
    "lib/LoanDesk.py is the system under test, a Robot Framework keyword library (robot.toml puts lib/ on the "
    "python-path, so `Library    LoanDesk` imports it). "
)
PROMPTS = {
    "bdd": _SUT + "Write Robot Framework tests for this feature under tests/ (resources may go to resources/), then "
    "check and run them with the rf-mcp tools until they pass.\n\n```gherkin\n" + FEATURE + "```\n",
    "plain": _SUT + "Write Robot Framework tests under tests/ (resources may go to resources/) for these rules, then "
    "check and run them with the rf-mcp tools until they pass:\n"
    "- A member can hold at most 3 books at a time; borrowing a fourth fails with \"Loan limit reached\". "
    "Borrowing a third book works.\n"
    "- Returning a book later than 14 days after borrowing costs 0.50 EUR per extra day: borrowed 2026-11-01 and "
    "returned 2026-11-15 costs 0.00, returned 2026-11-16 costs 0.50, returned 2026-11-21 costs 3.00.\n",
    "ac": _SUT + "Write keyword-driven Robot Framework tests under tests/ (resources may go to resources/) for this "
    "ticket, then check and run them with the rf-mcp tools until they pass.\n\n"
    "LIB-142 Loan limits and late fees\n"
    "Acceptance criteria:\n"
    "1. A member can hold at most 3 books; a fourth loan fails with \"Loan limit reached\", a third one works.\n"
    "2. A late return costs 0.50 EUR per day after the 14-day loan period: borrowed 2026-11-01, returned "
    "2026-11-15 costs 0.00, returned 2026-11-16 costs 0.50, returned 2026-11-21 costs 3.00.\n",
}
ARMS = ("A", "B", "C", "D", "E")


def instructions(cfg: ServerConfig, arm: str) -> str:
    skills = discover_skill_summaries(resolve_skill_roots(cfg))
    if arm in ("A", "B"):
        return proposed.before(cfg, skills, proposed.BROAD_ROW if arm == "B" else "")
    return proposed.build(cfg, skills, {"C": proposed.BROAD_ROW, "D": "", "E": proposed.NARROW_ROW}[arm])


def make_project(path: Path, python: str) -> Path:
    H.make_project(path, python)
    (path / "lib").mkdir()
    shutil.copy(HERE / "LoanDesk.py", path / "lib" / "LoanDesk.py")
    (path / "robot.toml").write_text(
        'paths = ["tests"]\noutput-dir = "results"\npython-path = ["lib", "resources"]\n', encoding="utf-8")
    return path


# --- grading ----------------------------------------------------------------------------------------------------

_STEP_PREFIXES = ("given ", "when ", "then ", "and ", "but ")


def quality(project: Path) -> dict[str, Any]:
    """How far the suite follows rf-bdd's conventions: six checks, `bdd_score` is the share that hold."""
    from robot.running.builder import ResourceFileBuilder, TestSuiteBuilder

    out: dict[str, Any] = {"tests": 0, "steps_only": False, "feature_meta": False, "feature_tag": False,
                           "rule_tag": False, "template": False, "step_docs": 0.0}
    try:
        suite = TestSuiteBuilder(allow_empty_suite=True).build(str(project / "tests"))
    except Exception as exc:  # noqa: BLE001 - an unparsable suite scores nothing
        out["error"] = str(exc)[:200]
        return out
    tests: list[Any] = []
    kws: list[Any] = []
    metas: list[dict[str, str]] = []

    def walk(s: Any) -> None:
        metas.append({k.lower(): v for k, v in s.metadata.items()})
        kws.extend(s.resource.keywords)
        tests.extend(s.tests)
        for child in s.suites:
            walk(child)

    walk(suite)
    for res in list((project / "resources").glob("**/*.resource")) + list((project / "tests").glob("**/*.resource")):
        try:
            kws.extend(ResourceFileBuilder().build(str(res)).keywords)
        except Exception:  # noqa: BLE001, S112 - a broken resource adds no keywords
            continue
    out["tests"] = len(tests)
    by_name = {k.name.lower().replace(" ", "").replace("_", ""): k for k in kws}

    def is_step(item: Any) -> bool:
        name = getattr(item, "name", None)
        return item.type == "KEYWORD" and bool(name) and name.lower().startswith(_STEP_PREFIXES)

    def steps_only(test: Any) -> bool:
        if test.template:  # an outline: the template keyword's own body must be the steps
            kw = by_name.get(test.template.lower().replace(" ", "").replace("_", ""))
            return kw is not None and bool(kw.body) and all(is_step(i) for i in kw.body)
        return bool(test.body) and all(is_step(i) for i in test.body)

    out["steps_only"] = bool(tests) and all(steps_only(t) for t in tests)
    out["feature_meta"] = any("feature" in m for m in metas)
    tags = [str(tag).lower() for t in tests for tag in t.tags]
    out["feature_tag"] = any(tag.startswith("feature:") for tag in tags)
    out["rule_tag"] = any(tag.startswith("rule:") for tag in tags)
    out["template"] = any(t.template for t in tests)
    out["step_docs"] = round(sum(1 for k in kws if (k.doc or "").strip()) / len(kws), 2) if kws else 0.0
    checks = [out["steps_only"], out["feature_meta"], out["feature_tag"], out["rule_tag"], out["template"],
              out["step_docs"] >= 0.8]
    out["bdd_score"] = round(sum(checks) / len(checks), 2)
    return out


def executed(project: Path) -> int:
    from robot.api import ExecutionResult

    try:
        return ExecutionResult(str(project / "results" / "output.xml")).statistics.total.total
    except Exception:  # noqa: BLE001 - no output.xml: nothing ran
        return 0


async def grade(client: Client, project: Path, run: Any, extra: dict[str, Any]) -> None:
    """rf_analyze clean, rf_run passing with at least three tests, and both mutants of LoanDesk caught."""
    if not any((project / "tests").rglob("*.robot")):
        run.error = run.error or "no .robot file under tests/"
        return
    _, res = await H.call(client, "rf_analyze", {})
    data = res.structured_content or {}
    errors = ((data.get("data") or {}).get("summary") or {}).get("errors")
    run.analyze_clean = not res.is_error and not errors
    _, res = await H.call(client, "rf_run", {})
    data = res.structured_content or {}
    run.run_passed = not res.is_error and data.get("exit_code") == 0
    extra["executed"] = executed(project)
    run.names_ok = extra["executed"] >= 3  # an outline in one [Template] test counts once
    run.passed = run.analyze_clean and run.run_passed and run.names_ok
    caught = []
    lib = project / "lib" / "LoanDesk.py"
    for bug in ("fee", "limit"):
        shutil.copy(HERE / f"LoanDesk_{bug}.py", lib)
        shutil.rmtree(lib.parent / "__pycache__", ignore_errors=True)  # same size, same second: no stale .pyc
        try:
            _, res = await H.call(client, "rf_run", {})
        finally:
            shutil.copy(HERE / "LoanDesk.py", lib)
            shutil.rmtree(lib.parent / "__pycache__", ignore_errors=True)
        caught.append((res.structured_content or {}).get("exit_code") not in (0, None))
    extra["caught"] = caught
    run.bug_caught = run.passed and all(caught)
    extra.update(quality(project))


# --- runs -------------------------------------------------------------------------------------------------------


async def one_run(env: dict[str, str], args: argparse.Namespace, model: str, arm: str, rep: int) -> dict[str, Any]:
    run = H.Run(model, args.task, arm, rep)
    slug = f"{model.replace('/', '_')}-{args.task}-{arm}-{rep}"
    project = make_project(Path(args.workdir) / "runs" / slug, args.python)
    cfg = ServerConfig(execution_mode="server", workspace_root=project)
    server = create_server(cfg)
    transcript: list[dict[str, Any]] = []
    extra: dict[str, Any] = {}
    started = time.monotonic()
    try:
        async with Client(server, mode="legacy") as client:
            try:
                await asyncio.wait_for(
                    H.agent_loop(env, client, instructions(cfg, arm), PROMPTS[args.task], run, args.max_turns,
                                 transcript, project, args.max_tokens),
                    args.run_timeout)
            except asyncio.TimeoutError:
                run.stop = "timeout"
            except Exception as exc:  # noqa: BLE001
                run.stop, run.error = "error", str(exc)[:500]
            await grade(client, project, run, extra)
            await H.call(client, "rf_repl", {"action": "stop", "stop_scope": "all"})
    except Exception as exc:  # noqa: BLE001
        run.error = run.error or str(exc)[:500]
    run.seconds = round(time.monotonic() - started, 1)
    (project / "transcript.json").write_text(json.dumps(transcript, indent=1)[:2_000_000], encoding="utf-8")
    return asdict(run) | extra | {
        "read_bdd": any(u.startswith("skill://rf-bdd/") for u in run.read),
        "read_bdd_refs": sum(1 for u in run.read if u.startswith("skill://rf-bdd/references/")),
        "read_language": any(u.startswith("skill://rf-language/") for u in run.read),
        "listed_resources": any(t.get("tool") == "list_resources" for t in transcript),
        "strict_pass": run.strict_pass,
    }


async def main_async(args: argparse.Namespace) -> None:
    env = H.load_env()
    if not env.get("OPENROUTER_API_KEY"):
        raise SystemExit("OPENROUTER_API_KEY is not set (environment or .env)")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["model"], r["task"], r["arm"], r["rep"]))
    jobs = [(m, a, r) for r in range(args.reps) for m in args.models for a in args.arms
            if (m, args.task, a, r) not in done]
    random.Random(11).shuffle(jobs)
    print(f"{len(jobs)} runs to do ({len(done)} already in {out})", flush=True)
    sem = asyncio.Semaphore(args.jobs)

    async def guarded(job: tuple[str, str, int]) -> None:
        async with sem:
            row = await one_run(env, args, *job)
            with out.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{row['model']} {row['arm']} r{row['rep']}: pass={row['passed']} bug={row['bug_caught']} "
                  f"bdd={row.get('bdd_score')} read_bdd={row['read_bdd']} lang={row['read_language']} "
                  f"turns={row['turns']} ${row['cost']:.3f} {row['stop']} {row['error'][:80]}", flush=True)

    await asyncio.gather(*(guarded(j) for j in jobs))


def print_instructions(args: argparse.Namespace) -> None:
    """Each arm's instructions for an evaluation project, and whether they are the server's own."""
    project = make_project(Path(args.workdir) / "probe", args.python)
    cfg = ServerConfig(execution_mode="server", workspace_root=project)
    server_text = create_server(cfg).instructions or ""
    for arm in args.arms:
        text = instructions(cfg, arm)
        same = " (the server's own instructions)" if text == server_text else ""
        print(f"===== arm {arm}: {len(text)} chars{same}")
        print(text)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--python", required=True, help="interpreter with robotframework for the evaluation projects")
    p.add_argument("--models", nargs="+", default=[])
    p.add_argument("--task", choices=list(PROMPTS), default="bdd")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=["A", "E"])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=H.MAX_TOKENS)
    p.add_argument("--run-timeout", type=float, default=1200)
    p.add_argument("--workdir", required=True, help="scratch folder for the run projects (outside the repo)")
    p.add_argument("--out", help="results JSONL; existing rows are kept and skipped")
    p.add_argument("--print-instructions", action="store_true", help="print each arm's instructions and stop")
    args = p.parse_args()
    if args.print_instructions:
        print_instructions(args)
        return
    if not args.models or not args.out:
        p.error("--models and --out are required for a run")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
