"""Create the environment the integration tests run against (change: run-skipped-tests).

    uv run python scripts/setup_test_envs.py [--with-deps] [--github-env]

It creates `.test-envs/integration` (Python 3.12) with Robot Framework, robotcode, the web and API
libraries the cookbook and Browser REPL tests need and the ledger fixture's packages, installs a
Playwright Chromium into `.test-envs/ms-playwright` with `rfbrowser init`, and prints the variables
the tests read. Run the tests with them set:

    uv run pytest -m integration --fail-on-skip -rs

`rfbrowser init` needs Node.js (node and npm). `--with-deps` installs Chromium's system packages
(Linux CI). `--github-env` also appends the variables to `$GITHUB_ENV` for the later steps of a job.

The libraries are pinned: a new Browser version is a deliberate edit here, and it changes this
file's hash, which keys the browser cache in CI.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ENVS = REPO / ".test-envs"
ENV = ENVS / "integration"
BROWSERS = ENVS / "ms-playwright"
PYTHON_VERSION = "3.12"

PACKAGES = [
    "robotframework",
    "robotcode[all]>=2.9.0",
    "robotframework-browser==21.0.0",
    "robotframework-seleniumlibrary==6.9.0",
    "robotframework-requests==0.9.7",
    # the ledger API fixture (tests/fixtures/ledger)
    "fastapi",
    "uvicorn",
    "python-multipart",
    "strawberry-graphql",
]


def _bin(name: str) -> Path:
    folder = ENV / ("Scripts" if os.name == "nt" else "bin")
    return folder / (f"{name}.exe" if os.name == "nt" else name)


def _run(*args: str | Path, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True, env=env)


def variables() -> dict[str, str]:
    python = _bin("python").as_posix()
    return {
        "RF_MCP_COOKBOOK_PYTHON": python,
        "RF_MCP_FIXTURE_PYTHON": python,
        "RF_MCP_WEB_PYTHON": python,
        "PLAYWRIGHT_BROWSERS_PATH": BROWSERS.as_posix(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--with-deps", action="store_true", help="also install Chromium's system packages (Linux)")
    parser.add_argument("--github-env", action="store_true", help="append the variables to $GITHUB_ENV")
    args = parser.parse_args(argv)

    missing = [tool for tool in ("node", "npm") if shutil.which(tool) is None]
    if missing:
        print(f"error: {' and '.join(missing)} not found. `rfbrowser init` needs Node.js (node and npm); "
              "install Node.js 22 and run this script again.", file=sys.stderr)
        return 2
    uv = os.environ.get("UV") or shutil.which("uv")
    if uv is None:
        print("error: uv not found; see https://docs.astral.sh/uv/", file=sys.stderr)
        return 2

    if not _bin("python").is_file():
        _run(uv, "venv", ENV, "--python", PYTHON_VERSION)
    _run(uv, "pip", "install", "--python", _bin("python"), *PACKAGES)
    env = {**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(BROWSERS)}
    _run(_bin("rfbrowser"), "init", *(["--with-deps"] if args.with_deps else []), "chromium", env=env)

    found = variables()
    print("\n# bash")
    for name, value in found.items():
        print(f'export {name}="{value}"')
    print("\n# PowerShell")
    for name, value in found.items():
        print(f'$env:{name} = "{value}"')
    print("\n# then: uv run pytest -m integration --fail-on-skip -rs")
    if args.github_env:
        github_env = os.environ.get("GITHUB_ENV")
        if not github_env:
            print("error: --github-env given but GITHUB_ENV is not set", file=sys.stderr)
            return 2
        with open(github_env, "a", encoding="utf-8") as fh:
            fh.writelines(f"{name}={value}\n" for name, value in found.items())
    return 0


if __name__ == "__main__":
    sys.exit(main())
