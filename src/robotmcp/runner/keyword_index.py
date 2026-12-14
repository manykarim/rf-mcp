"""Which installed library provides a keyword (repl-web-exploration, design D4: import on a missing keyword).

The index is built from libdoc in the project environment the first time a REPL send fails with "No keyword with
name 'X' found", and cached per interpreter and installed-package fingerprint. Candidates are the libraries the
skill catalogues know for the installed distributions, plus Robot Framework's standard libraries; one Python
process documents them all (about 2.5 s for Browser, SeleniumLibrary, RequestsLibrary, AppiumLibrary and the
standard libraries on the 2026-12-14 parity environment).
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
from pathlib import Path
from typing import Callable, Iterable, Mapping

from packaging.utils import canonicalize_name

logger = logging.getLogger(__name__)

STANDARD_LIBRARIES = ("Collections", "DateTime", "OperatingSystem", "Process", "String", "Telnet", "XML")
INDEX_BUDGET_SECONDS = 60

_LIBDOC_SCRIPT = """
import json, sys
from robot.libdocpkg import LibraryDocumentation
out = {}
for name in sys.argv[1:]:
    try:
        out[name] = [kw.name for kw in LibraryDocumentation(name).keywords]
    except Exception:
        out[name] = None
print(json.dumps(out))
"""

LibdocRunner = Callable[[Path, list[str], Path, float], "dict[str, list[str] | None] | None"]


def normalize(name: str) -> str:
    """Robot Framework's keyword name matching: case, spaces and underscores do not count."""
    return name.lower().replace(" ", "").replace("_", "")


def run_libdoc(interpreter: Path, libraries: list[str], cwd: Path, budget: float) -> dict[str, list[str] | None] | None:
    """{library: keyword names or None when it does not import} from one libdoc process; None past the budget."""
    try:
        proc = subprocess.run([str(interpreter), "-c", _LIBDOC_SCRIPT, *libraries], cwd=str(cwd), capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=budget, stdin=subprocess.DEVNULL)
        data = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 and proc.stdout.strip() else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        logger.info("Documenting %s with %s failed: %s", libraries, interpreter, exc)
        return None
    return data if isinstance(data, dict) else None


def candidate_libraries(inventory: Mapping[str, str], catalog_libraries: Iterable[tuple[str, str]]) -> list[str]:
    """Library names of the installed distributions (from (library, package) catalogue pairs) and the standard ones."""
    installed = {canonicalize_name(name) for name in inventory}
    found = [name for name, package in catalog_libraries if canonicalize_name(package) in installed]
    return list(dict.fromkeys([*found, *STANDARD_LIBRARIES]))


class KeywordIndex:
    """Normalized keyword name -> the candidate libraries that provide it, cached per environment."""

    def __init__(self, runner: LibdocRunner = run_libdoc, budget: float = INDEX_BUDGET_SECONDS) -> None:
        self._runner = runner
        self._budget = budget
        self._cache: dict[tuple, dict[str, list[str]] | None] = {}
        self._lock = threading.Lock()

    def providers(self, keyword: str, *, interpreter: Path, libraries: list[str], fingerprint: tuple,
                  cwd: Path) -> list[str] | None:
        """The libraries among `libraries` that provide `keyword`; None when the index could not be built."""
        prefix, dot, name = keyword.rpartition(".")
        if dot and prefix in libraries:  # `Browser.New Browser`: the library is named
            return [prefix]
        key = (str(interpreter), fingerprint, tuple(libraries))
        with self._lock:
            if key not in self._cache:
                self._cache[key] = self._build(interpreter, libraries, cwd)
            index = self._cache[key]
        if index is None:
            return None
        return list(index.get(normalize(keyword), []))

    def _build(self, interpreter: Path, libraries: list[str], cwd: Path) -> dict[str, list[str]] | None:
        data = self._runner(interpreter, libraries, cwd, self._budget)
        if data is None:
            return None
        index: dict[str, list[str]] = {}
        for library in libraries:
            for kw in data.get(library) or []:
                providers = index.setdefault(normalize(kw), [])
                if library not in providers:
                    providers.append(library)
        return index
