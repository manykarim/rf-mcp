"""Grade a reference suite that follows rf-bdd: analyze and run pass, both mutants are caught, the score is 1.0.

No model and no API key: this checks the grader and the fixtures. Run with `uv run python <this file>`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

from fastmcp.client import Client

import bdd_eval as E
from robotmcp.config import ServerConfig
from robotmcp.server import create_server

SUITE = """\
*** Settings ***
Documentation       As a library member
...                 I want to borrow books
...                 So that I can read them at home
Metadata            Feature    Book loans
Resource            loan_steps.resource
Test Tags           feature:book-loans


*** Test Cases ***
Borrowing a fourth book is refused
    [Tags]    rule:loan-limit
    Given Alice has 3 books on loan
    When Alice borrows "Dune"
    Then the loan is refused with "Loan limit reached"

Borrowing within the limit
    [Tags]    rule:loan-limit
    Given Alice has 2 books on loan
    When Alice borrows "Dune"
    Then Alice has 3 books on loan now

Return on the last day is free
    [Tags]    rule:late-fee
    [Template]    Late fee for a loan from ${borrowed} returned on ${returned} is ${fee} EUR
    2026-11-01    2026-11-15    0.00

One day late costs 0.50 EUR
    [Tags]    rule:late-fee
    [Template]    Late fee for a loan from ${borrowed} returned on ${returned} is ${fee} EUR
    2026-11-01    2026-11-16    0.50

Six days late cost 3.00 EUR
    [Tags]    rule:late-fee
    [Template]    Late fee for a loan from ${borrowed} returned on ${returned} is ${fee} EUR
    2026-11-01    2026-11-21    3.00
"""

RESOURCE = r"""*** Settings ***
Library     LoanDesk


*** Variables ***
${REFUSAL}      ${EMPTY}


*** Keywords ***
${member} has ${count:\d+} books on loan
    [Documentation]    Lends ${count} books to ${member}.
    FOR    ${i}    IN RANGE    ${count}
        Borrow Book    ${member}    Book ${i}
    END

${member} borrows "${title}"
    [Documentation]    ${member} tries to borrow ${title}; a refusal is kept.
    ${status}    ${message}    Run Keyword And Ignore Error    Borrow Book    ${member}    ${title}
    VAR    ${REFUSAL}    ${message}    scope=TEST

the loan is refused with "${reason}"
    [Documentation]    The last loan was refused with ${reason}.
    Should Be Equal    ${REFUSAL}    ${reason}

${member} has ${count:\d+} books on loan now
    [Documentation]    ${member} has ${count} books on loan.
    ${n}    Get Loan Count    ${member}
    Should Be Equal As Integers    ${n}    ${count}

Late fee for a loan from ${borrowed} returned on ${returned} is ${fee} EUR
    [Documentation]    One row of the late fee outline.
    Given Alice borrowed "Dune" on ${borrowed}
    When Alice returns "Dune" on ${returned}
    Then Alice owes ${fee} EUR

${member} borrowed "${title}" on ${day}
    [Documentation]    ${member} borrows ${title} on ${day}.
    Borrow Book    ${member}    ${title}    ${day}

${member} returns "${title}" on ${day}
    [Documentation]    ${member} returns ${title} on ${day}.
    Return Book    ${member}    ${title}    ${day}

${member} owes ${fee} EUR
    [Documentation]    ${member}'s fees total ${fee} EUR.
    ${owed}    Get Fees    ${member}
    Should Be Equal As Numbers    ${owed}    ${fee}
"""


async def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        project = E.make_project(Path(tmp) / "smoke", sys.executable)
        (project / "tests" / "loans.robot").write_text(SUITE, encoding="utf-8")
        (project / "resources").mkdir()
        (project / "resources" / "loan_steps.resource").write_text(RESOURCE, encoding="utf-8")
        run = E.H.Run("reference", "bdd", "-", 0)
        extra: dict = {}
        async with Client(create_server(ServerConfig(execution_mode="server", workspace_root=project)),
                          mode="legacy") as client:
            await E.grade(client, project, run, extra)
            await E.H.call(client, "rf_repl", {"action": "stop", "stop_scope": "all"})
    print(f"analyze clean: {run.analyze_clean}, run passed: {run.run_passed}, tests executed: {extra.get('executed')}")
    print(f"bugs caught (fee, limit): {extra.get('caught')}, score: {extra.get('bdd_score')}")
    print(json.dumps({k: extra.get(k) for k in ("steps_only", "feature_meta", "feature_tag", "rule_tag", "template",
                                                "step_docs")}))
    ok = run.passed and run.bug_caught and extra.get("bdd_score") == 1.0
    print("smoke: OK" if ok else f"smoke: FAILED {run.error}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
