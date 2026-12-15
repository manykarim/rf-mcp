"""run-skipped-tests: `--fail-on-skip` turns a skipped test into a failed run that names it."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _pytest(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "test_one_skip.py").write_text(
        "import pytest\n\n"
        "def test_runs():\n    pass\n\n"
        "def test_needs_a_browser():\n    pytest.skip('set RF_MCP_WEB_PYTHON')\n\n"
        "@pytest.mark.xfail(reason='known')\ndef test_known():\n    assert False\n",
        encoding="utf-8",
    )
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider",
         "--rootdir", str(tmp_path), str(tmp_path / "test_one_skip.py"), *args],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )


def test_a_skip_fails_the_run_and_is_named(tmp_path: Path) -> None:
    run = _pytest(tmp_path, "--fail-on-skip")
    assert run.returncode == 1, run.stdout + run.stderr
    assert "test_one_skip.py::test_needs_a_browser: set RF_MCP_WEB_PYTHON" in run.stdout
    assert "test_known" not in run.stdout.split("--fail-on-skip")[-1]  # an xfail is not a skip


def test_without_the_option_a_skip_passes(tmp_path: Path) -> None:
    run = _pytest(tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "1 passed, 1 skipped, 1 xfailed" in run.stdout
