"""Every robotcode version floor named in the docs equals MIN_ROBOTCODE (fix-command-and-hint-bugs 5.2)."""

from __future__ import annotations

import re
from pathlib import Path

from robotmcp.runner.environment import MIN_ROBOTCODE

ROOT = Path(__file__).resolve().parents[1]
FLOOR = re.compile(r"robotcode[^\n]{0,40}?\b(2\.\d+\.\d+(?:\.dev\d+)?)\b")
# A line that must keep an older number (for example in a historical note) carries this marker.
OPT_OUT = "<!-- version-floor: historical -->"


def _docs() -> list[Path]:
    return [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]


def test_docs_name_the_current_robotcode_floor() -> None:
    stale: list[str] = []
    seen = 0
    for path in _docs():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if OPT_OUT in line:
                continue
            for match in FLOOR.finditer(line):
                seen += 1
                if match.group(1) != MIN_ROBOTCODE:
                    stale.append(f"{path.relative_to(ROOT)}:{number}: {match.group(1)}")
    assert seen > 0
    assert stale == [], f"robotcode floors that are not {MIN_ROBOTCODE}: {stale}"
