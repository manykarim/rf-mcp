"""Large session output saved to files (repl-output-files, design D2-D6).

Small agents turned concise output off as soon as a parameter allowed it (`repl-web-exploration` E1: 167 of 356
sends), and robotcode's REPL echoes a returned value cut to 200 characters, so the full text of a page source or a
long JavaScript result reached nobody. Coding agents search files well, so the full text goes to a file under the
project's output folder, and the response keeps a short stand-in with the path.

Layout: `<output folder>/rf-mcp/<session id>/NNN-<kind>.<ext>`; `rf-mcp/.gitignore` ignores the whole folder.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from collections.abc import Collection
from pathlib import Path

FOLDER = "rf-mcp"
SAVE_LIMIT = 1500  # characters of one log message or value; the same threshold as snapshot reduction
KEEP_FILES = 50  # newest files kept per session
STALE_SECONDS = 24 * 3600  # when robotcode cannot list its sessions, folders not written to for this long are removed
HEAD_CHARS = 300  # characters of a saved text shown inline
LONG_LINE = 1000  # HTML or XML with a longer line gets a line break before each tag

_NUMBERED = re.compile(r"^(\d{3,})-")
_HTML = re.compile(r"<(?:!doctype\s+html|html|head|body|div|span|form|table|script|meta|link)\b", re.I)
_XML = re.compile(r"^(?:<\?xml|<hierarchy\b|<AppiumAUT\b|<XCUIElementType)")


def sniff(text: str) -> tuple[str, str]:
    """(kind, extension) of a saved text: html, xml, json or text."""
    head = text.lstrip()[:2000]
    if _XML.match(head):
        return "xml", ".xml"
    if head.startswith("<") and _HTML.search(head):
        return "html", ".html"
    if head[:1] in "[{":
        try:
            json.loads(text)
            return "json", ".json"
        except ValueError:
            pass
    return "text", ".txt"


def searchable(text: str, ext: str) -> str:
    """HTML or XML with a line longer than LONG_LINE characters gets a line break before each tag, so that a search
    for one id returns that element's line instead of the whole page. The file is for searching, not for rendering."""
    if ext not in (".html", ".xml") or max((len(line) for line in text.split("\n")), default=0) <= LONG_LINE:
        return text
    return re.sub(r">\s*<", ">\n<", text)


def head(text: str, limit: int = HEAD_CHARS) -> str:
    """The first lines of a text, up to `limit` characters (cut at a line end when there is one)."""
    if len(text) <= limit:
        return text
    cut = text[:limit]
    newline = cut.rfind("\n")
    return cut[:newline] if newline > limit // 3 else cut


def describe(text: str, path: Path) -> str:
    """The stand-in note of a saved text: its size and where the whole text is."""
    lines = text.count("\n") + 1
    return f"... ({len(text):,} characters, {lines:,} lines; the whole text is in {path})"


def search_hint() -> str:
    """How to use the saved files, given once per response."""
    hint = ('Output over 1,500 characters was saved to the files in `output_files`. Search a file instead of reading it '
            'whole: grep -n -i "<text>" "<file>"')
    if sys.platform == "win32":
        hint += ' (PowerShell: Select-String -Path "<file>" -Pattern "<text>")'
    return hint + "."


class SessionFiles:
    """The saved output files of one session."""

    def __init__(self, base: Path, session_id: str) -> None:
        self.base = base  # <output folder>/rf-mcp
        self.folder = base / session_id

    def _prepare(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        ignore = self.base / ".gitignore"
        if not ignore.exists():
            ignore.write_text("# rf-mcp's saved session output\n*\n", encoding="utf-8")

    def _next_number(self) -> int:
        numbers = [int(m.group(1)) for p in self.folder.iterdir() if (m := _NUMBERED.match(p.name))]
        return max(numbers, default=0) + 1

    def _prune(self) -> None:
        files = sorted((int(m.group(1)), p) for p in self.folder.iterdir() if (m := _NUMBERED.match(p.name)))
        for _, path in files[:-KEEP_FILES]:
            path.unlink(missing_ok=True)

    def save(self, text: str, kind: str | None = None) -> Path:
        """Write `text` to the next numbered file; `kind="snapshot"` writes YAML, other kinds are sniffed. Raises
        OSError when the file cannot be written."""
        self._prepare()
        kind_ext = ("snapshot", ".yml") if kind == "snapshot" else sniff(text)
        path = self.folder / f"{self._next_number():03d}-{kind_ext[0]}{kind_ext[1]}"
        path.write_text(searchable(text, kind_ext[1]), encoding="utf-8")
        self._prune()
        return path

    def reserve(self) -> Path:
        """A path for a value the session itself writes (`finish` gives it its extension). Raises OSError."""
        self._prepare()
        path = self.folder / f"{self._next_number():03d}-value.tmp"
        path.write_text("", encoding="utf-8")
        return path

    def finish(self, path: Path) -> Path:
        """Name a file the session wrote after its content, make it searchable, and keep the newest files."""
        text = path.read_text(encoding="utf-8", errors="replace")
        kind, ext = sniff(text)
        final = path.with_name(path.name.replace("value.tmp", f"{kind}{ext}"))
        final.write_text(searchable(text, ext), encoding="utf-8")
        if final != path:
            path.unlink(missing_ok=True)
        self._prune()
        return final

    def remove(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


def remove_all(base: Path) -> None:
    """Remove every session folder under `base` (a project-wide stop)."""
    if base.is_dir():
        for folder in base.iterdir():
            if folder.is_dir():
                shutil.rmtree(folder, ignore_errors=True)


def sweep(base: Path, live: Collection[str] | None, now: float | None = None) -> list[Path]:
    """Remove the folders of sessions that ended without a stop (idle timeout, a lost client, a crash): every session
    folder whose id robotcode no longer lists in `live`. When robotcode could not list its sessions (`live` is None),
    only folders not written to for STALE_SECONDS. Returns the removed folders."""
    if not base.is_dir():
        return []
    now = time.time() if now is None else now
    removed = []
    for folder in base.iterdir():
        if not folder.is_dir():
            continue
        if live is None:
            newest = max((p.stat().st_mtime for p in folder.iterdir()), default=folder.stat().st_mtime)
            if now - newest <= STALE_SECONDS:
                continue
        elif folder.name in live:
            continue
        shutil.rmtree(folder, ignore_errors=True)
        removed.append(folder)
    return removed


def strip_helper_lines(saved: Path, folder: Path) -> bool:
    """Remove from a `.save` file the lines of rf-mcp's own statements, which name the session's file folder; True
    when the file changed. Each such statement is one line (one input per recorded entry)."""
    marker = f"/{FOLDER}/{folder.name}/"
    try:
        text = saved.read_text(encoding="utf-8")
    except OSError:
        return False
    lines = text.split("\n")
    kept = [line for line in lines if marker not in line]
    if len(kept) == len(lines):
        return False
    saved.write_text("\n".join(kept), encoding="utf-8")
    return True


# A Python function, inlined in one `Evaluate` line, that writes a value as text: a string as it is, a dict, list or
# tuple as indented JSON (non-JSON values as their text), anything else as `str()`. No two spaces in a row (Robot
# Framework's separator), no `#` (a comment) and no backslash (an escape) may appear in it.
_WRITE = ("lambda v, p: __import__('pathlib').Path(p).write_text(v if isinstance(v, str) else "
          "__import__('json').dumps(v, indent=2, ensure_ascii=False, default=str) if isinstance(v, (dict, list, tuple)) "
          "else str(v), encoding='utf-8')")


def helper_statement(targets: list[tuple[str | None, Path]]) -> str:
    """One `Evaluate` line that writes each target (None: the last value `$_`, else the variable `$name`) to its path
    and returns `$_`, so that `${_}` keeps its value. Paths use forward slashes: Robot Framework reads a backslash
    as an escape (`\\U` in `C:\\Users`)."""
    # `$name` may not appear inside a lambda (Robot Framework: "used in a scope where it cannot be seen"), so the
    # writer is bound with `:=` and called at the top level of the expression.
    writes = [f"w(${name or '_'}, {path.as_posix()!r})" for name, path in targets]
    writes[0] = f"(w := {_WRITE})" + writes[0][1:]
    return f"Evaluate    [{', '.join(writes)}, $_][-1]"
