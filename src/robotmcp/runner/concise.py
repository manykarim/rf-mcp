"""Concise REPL/debug output (repl-web-exploration, design D1-D3).

robotcode prints a session send as console text: `[ LEVEL ] message` log entries (a message may continue on the
next lines), `[ FAIL ]` and `=> <value>` echoes of returned values. Small agents spent a third of that text on
routine library logging ("Clicks the element ...", browser launch options) and on echoes of values a log line had
already shown. robotcode's REPL has no log level option, and `Set Log Level    WARN` would also hide `Log` output
and the snapshot `Get Aria Snapshot` logs at INFO, so rf-mcp filters the text of each passed part.

With a `saver` (repl-output-files), a log message over SAVE_LIMIT characters, in passed and failed parts, is written
to a file and replaced by a stand-in: the reduced snapshot, or the first lines and the file's path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from robotmcp.runner.output_files import SAVE_LIMIT, describe, head

# Writes a text to a file and returns its path, or None when it cannot (kind "snapshot" or None for "sniff it").
Saver = Callable[[str, "str | None"], "Path | None"]

_ENTRY = re.compile(r"^\[ (TRACE|DEBUG|INFO|HTML|WARN|ERROR|FAIL|SKIP|CONSOLE) \] ?")
_ECHO = "=> "

# Routine library messages of passed keywords, matched at the start of an INFO message (the whole message,
# continuation lines included, is dropped). Seeded from the 2026-12-14 parity transcripts (502k characters of
# rf_repl/rf_debug output from Claude Haiku, gpt-6-luna and Gemini 4 Hydrogen on four web tasks).
ROUTINE_INFO = tuple(re.compile(p, re.S) for p in (
    # Browser
    r"Clicks the element ", r"Fills the text ", r"Types the text ", r"Selects the option\(s\) ",
    r"Successfully created (?:browser|context)", r"Successfully initialized new page object", r"Starting Browser process ",
    r"Successfully opened URL ", r"Waited for Element with selector ", r"JavaScript executed successfully",
    r"Aria snapshot received successfully", r"\{\s*\"browser\":", r"\{\s*['\"]acceptDownloads['\"]",
    # SeleniumLibrary
    r"Clicking (?:element|button|link|image) ", r"Typing text ", r"Opening browser ", r"Executing JavaScript:",
    r"Verifying element ",
    # BuiltIn: the argument types of a passed `Should Be Equal`
    r"Argument types are:",
))

_ECHO_PREFIX = 60  # characters of an echoed string that must appear in an earlier log entry of the part


@dataclass
class Entry:
    """One log entry (`[ LEVEL ] ...` plus its continuation lines), one `=>` echo, or other text."""

    kind: str  # "log" | "echo" | "other"
    level: str = ""
    lines: list[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        """The log message without the `[ LEVEL ]` marker, continuation lines included."""
        return "\n".join([_ENTRY.sub("", self.lines[0], count=1), *self.lines[1:]])

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def parse_entries(text: str) -> list[Entry]:
    """Split robotcode session output into log entries, echoes and other text, keeping every line."""
    entries: list[Entry] = []
    for line in text.split("\n"):
        m = _ENTRY.match(line)
        if m:
            entries.append(Entry("log", m.group(1), [line]))
        elif line.startswith(_ECHO):
            entries.append(Entry("echo", "", [line]))
        elif entries and entries[-1].kind == "log":
            entries[-1].lines.append(line)
        elif entries and entries[-1].kind == "other":
            entries[-1].lines.append(line)
        else:
            entries.append(Entry("other", "", [line]))
    return entries


def is_routine(entry: Entry) -> bool:
    return entry.kind == "log" and entry.level == "INFO" and any(p.match(entry.message) for p in ROUTINE_INFO)


def _echo_string(line: str) -> str | None:
    """The string an `=> '...'` echo shows, unescaped as far as its comparison needs; None for other values."""
    value = line[len(_ECHO):].strip()
    if len(value) < 2 or value[0] not in "'\"" or value[-1] != value[0]:
        return None
    return value[1:-1].replace("\\n", "\n").replace("\\t", "\t").replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\")


def is_repeated_echo(entry: Entry, logged: str) -> bool:
    """True for an `=> '...'` echo whose beginning an earlier log entry of the same part already showed."""
    if entry.kind != "echo":
        return False
    value = _echo_string(entry.lines[0])
    if value is None or not value.strip():
        return False
    prefix = value[:_ECHO_PREFIX]
    if len(prefix) < 4:  # short values only count when logged as that quoted value (`Text: ['1']`)
        return f"'{prefix}'" in logged or f'"{prefix}"' in logged
    if prefix in logged:
        return True
    # repr escapes more than `_echo_string` undoes (`` for an icon font character in a snapshot): compare the
    # echo as printed with the repr of the logged text
    raw = entry.lines[0][len(_ECHO):].strip()[1:1 + _ECHO_PREFIX]
    return len(raw) >= _ECHO_PREFIX // 2 and raw in repr(logged)


def concise_output(text: str, passed: bool, saver: Saver | None = None) -> str:
    """The output of a passed part without routine INFO entries and repeated echoes, with snapshots over
    SNAPSHOT_LIMIT characters reduced (`reduce_snapshot`). With a `saver`, log messages over SAVE_LIMIT characters of
    passed and failed parts go to files (`_stand_in`). Other output is returned unchanged."""
    if not text or (not passed and saver is None):
        return text
    kept: list[Entry] = []
    logged: list[str] = []
    for entry in parse_entries(text):
        if entry.kind == "log":
            logged.append(entry.message)
            if passed and is_routine(entry):
                continue
            snapshot = snapshot_of(entry)
            if snapshot is not None and len(snapshot) > SNAPSHOT_LIMIT:
                entry = _reduced(entry, snapshot, saver(snapshot, "snapshot") if saver else None)
            elif snapshot is None and saver is not None and len(entry.message.rstrip("\n")) > SAVE_LIMIT:
                path = saver(entry.message.rstrip("\n"), None)
                if path is not None:
                    entry = _stand_in(entry, path)
        elif passed and is_repeated_echo(entry, "\n".join(logged)):
            continue
        kept.append(entry)
    return "\n".join(e.text for e in kept)


def _trailing_blank_lines(entry: Entry) -> list[str]:
    return [""] * (len(entry.lines) - len("\n".join(entry.lines).rstrip("\n").split("\n")))


def _stand_in(entry: Entry, path: Path) -> Entry:
    """A saved log message: its first lines and where the whole text is."""
    message = entry.message.rstrip("\n")
    lines = f"[ {entry.level} ] {head(message)}".split("\n")
    return Entry("log", entry.level, [*lines, describe(message, path), *_trailing_blank_lines(entry)])


def snapshot_of(entry: Entry) -> str | None:
    """The snapshot text of a `Get Aria Snapshot` log entry; None for other entries."""
    if entry.kind != "log" or entry.level != "INFO":
        return None
    message = entry.message
    return message[len(_SNAPSHOT_HEAD):].rstrip("\n") if message.startswith(_SNAPSHOT_HEAD) else None


def last_snapshot(text: str) -> str | None:
    """The full text of the last snapshot in a send's output (what `rf_repl action="find"` searches)."""
    found = [s for s in (snapshot_of(e) for e in parse_entries(text)) if s]
    return found[-1] if found else None


def _reduced(entry: Entry, snapshot: str, path: Path | None = None) -> Entry:
    reduced, hidden = reduce_snapshot(snapshot)
    where = (f"The whole snapshot is in {path}: search it there or" if path is not None else "Search them")
    note = (f"(rf-mcp: {hidden} of the snapshot's lines are hidden: text, URLs, list items, more options. {where} "
            f'with rf_repl action="find" statement="<text or regex>".)')
    lines = f"[ {entry.level} ] {_SNAPSHOT_HEAD}{reduced}".split("\n")
    return Entry("log", entry.level, [*lines, note, *_trailing_blank_lines(entry)])


# ------------------------------------------------------------------------------------------- snapshots (D3)

SNAPSHOT_LIMIT = 1500  # characters; a scoped snapshot (a form, a dialog) usually stays below and is returned whole
_SNAPSHOT_HEAD = "Aria Snapshot: "
KEEP_ROLES = frozenset({
    # interactive
    "button", "link", "textbox", "searchbox", "checkbox", "radio", "combobox", "listbox", "option", "spinbutton",
    "slider", "switch", "tab", "menuitem", "menuitemcheckbox", "menuitemradio", "treeitem", "iframe",
    # landmarks and structure an agent scopes to
    "banner", "main", "navigation", "contentinfo", "complementary", "region", "search", "form", "dialog", "alertdialog",
    "alert", "group", "radiogroup", "tablist", "menu", "menubar", "heading",
})
_UNNAMED_CONTROLS = frozenset({"textbox", "searchbox", "combobox", "listbox", "spinbutton", "slider", "checkbox",
                               "radio", "switch"})
_SNAPSHOT_LINE = re.compile(r"^(?P<indent>\s*)- (?P<role>[\w-]+)(?P<rest>.*)$")
_SUFFIXES = re.compile(r"\s*\[(?:cursor|ref)=[^\]]*\]")
OPTIONS_SHOWN = 4  # of a longer option list: the first ones and the selected ones; the rest is counted


def _named(rest: str) -> bool:
    return rest.startswith(' "') and not rest.startswith(' ""')


def _is_label(parsed: list[re.Match | None], i: int) -> bool:
    """A `text:` line that is the visible label of the control after it: the next sibling is an unnamed control, or
    a container whose first child is a control (`- text: Right Hand Drive` above `- paragraph:` with radios)."""
    indent = len(parsed[i].group("indent"))  # type: ignore[union-attr]
    nxt = parsed[i + 1] if i + 1 < len(parsed) else None
    if not nxt or len(nxt.group("indent")) != indent:
        return False
    if nxt.group("role") in _UNNAMED_CONTROLS:
        return not _named(nxt.group("rest"))
    child = parsed[i + 2] if i + 2 < len(parsed) else None
    return bool(nxt.group("rest").endswith(":") and child and len(child.group("indent")) > indent
                and child.group("role") in _UNNAMED_CONTROLS)


def reduce_snapshot(snapshot: str) -> tuple[str, int]:
    """Keep the interactive, landmark and heading lines of an aria snapshot; return (text, number of lines hidden).

    - A `text:` line that labels the control after it stays (`- text: Engine Performance [kW]` above `- textbox`).
    - Images stay only with a name, links only with a non-empty one.
    - Of more than OPTIONS_SHOWN + 1 options, the first OPTIONS_SHOWN and the selected ones stay, plus a count.
    - Kept lines are indented under their nearest kept ancestor; `[cursor=...]`/`[ref=...]` suffixes are dropped,
      and so is the trailing `:` of a line whose children were all hidden.
    """
    lines = snapshot.split("\n")
    parsed = [_SNAPSHOT_LINE.match(line) for line in lines]
    kept: list[tuple[int, str]] = []  # (original indent, line without its indent)
    options: list[tuple[int, str]] = []

    def flush_options() -> None:
        if len(options) > OPTIONS_SHOWN + 1:
            shown = [o for n, o in enumerate(options) if n < OPTIONS_SHOWN or "[selected]" in o[1]]
            kept.extend(shown)
            kept.append((options[0][0], f"- ... ({len(options) - len(shown)} more options)"))
        else:
            kept.extend(options)
        options.clear()

    for i, m in enumerate(parsed):
        if not m:
            continue
        role, rest, indent = m.group("role"), m.group("rest"), len(m.group("indent"))
        if role != "option" and options:
            flush_options()
        if role == "text":
            keep = _is_label(parsed, i)
        elif role in ("img", "link"):
            keep = _named(rest)
        else:
            keep = role in KEEP_ROLES
        if keep:
            (options if role == "option" else kept).append((indent, _SUFFIXES.sub("", lines[i].strip())))
    flush_options()
    out: list[str] = []
    ancestors: list[int] = []
    for n, (indent, text) in enumerate(kept):
        while ancestors and ancestors[-1] >= indent:
            ancestors.pop()
        has_child = n + 1 < len(kept) and kept[n + 1][0] > indent
        out.append("  " * len(ancestors) + (text if has_child or not text.endswith(":") else text[:-1]))
        ancestors.append(indent)
    return "\n".join(out), sum(1 for line in lines if line.strip()) - len(out)


FIND_CONTEXT = 2  # lines before and after a match
_REGEX_CHARS = re.compile(r"[.*+?\[\]()|^$\{}]")


def find_in_snapshot(snapshot: str, query: str) -> tuple[str, int]:
    """The snapshot lines that contain `query` (case-insensitive) or match it as a regular expression, each with
    FIND_CONTEXT lines around it and `...` between separate places; return (text, number of matching lines)."""
    lines = snapshot.split("\n")
    needle = query.strip().lower()
    pattern = None
    if _REGEX_CHARS.search(query):
        try:
            pattern = re.compile(query.strip(), re.I)
        except re.error:
            pattern = None
    hits = [i for i, line in enumerate(lines) if needle in line.lower() or (pattern is not None and pattern.search(line))]
    shown: list[str] = []
    last = -1
    for i in hits:
        start, end = max(0, i - FIND_CONTEXT), min(len(lines), i + FIND_CONTEXT + 1)
        if last >= 0 and start > last:
            shown.append("...")
        shown.extend(lines[max(start, last):end])
        last = max(last, end)
    return "\n".join(shown), len(hits)


# ------------------------------------------------------------------------------------------- cut values (repl-output-files D3)

# robotcode echoes a returned value through reprlib (a string cut to 200 characters, 20 list items, 50 dict items),
# and Robot Framework logs an assigned value cut to 200 characters plus `...`.
_ASSIGN = re.compile(r"^[$@&]\{(?P<name>[^}]+)\} = (?P<value>.*)$", re.S)
_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")
CUT_REPR = 190  # a cut string repr is about 200 characters long


@dataclass
class CutValue:
    """A value the output shows cut: an `=> ...` echo (name None) or an assignment `${name} = ...`."""

    index: int  # of the entry in parse_entries(text)
    name: str | None
    shown: str  # the line as printed


def _is_cut_repr(value: str) -> bool:
    value = value.strip()
    if value[:1] in "'\"" or value[:2] in ("b'", 'b"'):
        return len(value) >= CUT_REPR and "..." in value
    return value.endswith(("...]", "...)", "...}"))  # reprlib's cut of a list, tuple, set or dict


def cut_values(text: str) -> list[CutValue]:
    """The cut echoes and cut assignments of a part's (concise) output, in output order."""
    found: list[CutValue] = []
    entries = parse_entries(text)
    for i, entry in enumerate(entries):
        if entry.kind == "echo" and _is_cut_repr(entry.lines[0][len(_ECHO):]):
            found.append(CutValue(i, None, entry.lines[0]))
        elif entry.kind == "log" and entry.level == "INFO":
            m = _ASSIGN.match(entry.message.rstrip("\n"))
            if not m or len(m.group("value")) < 200 or not m.group("value").endswith("..."):
                continue
            # a value the part also logged (`Log    ${text}`) is shown or saved with that log line
            prefix = m.group("value")[:_ECHO_PREFIX]
            if not any(j != i and e.kind == "log" and prefix in e.message for j, e in enumerate(entries)):
                found.append(CutValue(i, m.group("name").strip(), entry.lines[0]))
    return found


def last_echo_index(text: str) -> int | None:
    """The index of the last `=>` echo when nothing but blank lines follows it (its value may be `${_}`)."""
    entries = parse_entries(text)
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].kind == "echo":
            return i
        if entries[i].text.strip():
            return None
    return None


def can_name(name: str) -> bool:
    """Whether `$name` can refer to the variable inside `Evaluate`."""
    return bool(_IDENTIFIER.match(name))


def replace_entries(text: str, replacements: dict[int, list[str]]) -> str:
    """The text with the entries at the given indexes (of parse_entries) replaced by the given lines."""
    out: list[str] = []
    for i, entry in enumerate(parse_entries(text)):
        out.extend(replacements.get(i, entry.lines))
    return "\n".join(out)
