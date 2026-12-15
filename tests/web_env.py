"""The Python environments the integration tests run against (see README, "Running the full test suite").

`scripts/setup_test_envs.py` creates one and prints the variables:

- `RF_MCP_COOKBOOK_PYTHON`: Robot Framework with the libraries under test, for the cookbook suites.
- `RF_MCP_FIXTURE_PYTHON`: fastapi, uvicorn, python-multipart and strawberry-graphql for the ledger fixture.
- `RF_MCP_WEB_PYTHON`: Browser and SeleniumLibrary for the REPL tests; falls back to `RF_MCP_COOKBOOK_PYTHON`.
- `PLAYWRIGHT_BROWSERS_PATH`: where `rfbrowser init` put the Playwright browsers, when not the default.
"""

from __future__ import annotations

import os
import subprocess
import time
import urllib.request

import pytest

# Output of a run whose library is installed but whose browser or driver is not.
MISSING_BROWSER_MARKERS = (
    "Executable doesn't exist",
    "rfbrowser init",
    "Unable to obtain driver",
    "cannot find Chrome binary",
)


def has_modules(python: str, *modules: str) -> bool:
    """Whether `python` can import every one of `modules`."""
    code = "import importlib, sys; [importlib.import_module(m) for m in sys.argv[1:]]"
    return subprocess.run([python, "-c", code, *modules], capture_output=True, check=False).returncode == 0


def web_python() -> str | None:
    """The Python for the Browser and SeleniumLibrary REPL tests, or None when none is configured."""
    return os.environ.get("RF_MCP_WEB_PYTHON") or os.environ.get("RF_MCP_COOKBOOK_PYTHON") or None


def require_web_python(*libraries: str) -> str:
    """`web_python()`, or skip the test when none is configured or it lacks one of `libraries`."""
    python = web_python()
    if python is None:
        pytest.skip(f"set RF_MCP_WEB_PYTHON (or RF_MCP_COOKBOOK_PYTHON) to a Python with {' and '.join(libraries)}")
    if not has_modules(python, *libraries):
        pytest.skip(f"needs {' and '.join(libraries)} in {python} (RF_MCP_WEB_PYTHON)")
    return python


def wait_http(url: str, timeout: float = 30) -> None:
    """Wait until `url` answers, or raise RuntimeError."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"{url} did not come up")


def missing_browser(library: str, output: str) -> str | None:
    """The skip reason when `output` shows `library` without its browser, else None."""
    marker = next((m for m in MISSING_BROWSER_MARKERS if m in output), None)
    if marker is None:
        return None
    return f"{library} is installed but its browser is not ({marker!r}); run `rfbrowser init` or set PLAYWRIGHT_BROWSERS_PATH"
