"""Checks of a REPL or debug `send` before it runs (repl-web-exploration, design D5).

They refuse a statement that cannot do what the agent meant, without starting a session command and without
rewriting it: a silent rewrite would leave the same mistake in the `.robot` file the agent writes afterwards.

- An unknown REPL dot-command (`.lib Browser`): robotcode answers "Unknown dot-command" after a round trip; the
  refusal names the command to use instead.
- A keyword argument starting with `#` (`Get Element Count    #make`): Robot Framework reads it as the start of a
  comment, so the keyword runs without that argument.
"""

from __future__ import annotations

import re

# `robotcode repl` `.help` (robotcode 2.9.0.dev230): command -> its short aliases. robotcode accepts a unique prefix
# of a command too (`.k` = `.kw`) and refuses an ambiguous one (`.de`). tests/test_send_checks.py compares this
# table with the `.help` output of the installed robotcode.
REPL_DOT_COMMANDS: dict[str, tuple[str, ...]] = {
    # session
    "clear": (), "cwd": (), "doc": (), "exit": ("quit",), "help": (), "imports": (), "kw": (), "save": (), "vars": ("v",),
    # debugger
    "abort": (), "break": ("b",), "breakpoints": ("bp",), "catch": (), "commands": (), "condition": (),
    "continue": ("c",), "debug": (), "delete": (), "detach": (), "disable": (), "display": (), "down": ("d",),
    "enable": (), "frame": ("f",), "ignore": (), "list": ("l",), "next": ("n",), "pprint": ("pp",), "print": ("p",),
    "return": ("r",), "set": (), "source": (), "step": ("s",), "tbreak": (), "undisplay": (), "until": (),
    "up": ("u",), "whatis": (), "where": ("w",),
}
_ALIASES = {alias: name for name, aliases in REPL_DOT_COMMANDS.items() for alias in aliases}

# Dot-commands agents sent that the REPL does not have (2026-12-14 parity runs: `.lib Browser`), and what to use.
_DOT_MISTAKES: dict[str, str] = {
    "lib": "doc", "library": "doc", "libdoc": "doc", "libraries": "imports", "libs": "imports",
    "keywords": "kw", "keyword": "kw", "kws": "kw", "variables": "vars", "variable": "vars",
}

_SEPARATOR = re.compile(r" {2,}|\t")
_HASH_ARGUMENT = re.compile(r"#[\w-]")


def _resolve(word: str) -> list[str]:
    """The commands a dot-command word means: one for a command, alias or unique prefix; several when ambiguous."""
    if word in REPL_DOT_COMMANDS:
        return [word]
    if word in _ALIASES:
        return [_ALIASES[word]]
    return [name for name in REPL_DOT_COMMANDS if name.startswith(word)]


def _dot_lines(statement: str) -> list[str]:
    """The lines a REPL send runs as dot-commands (see `split_debug_batch`); `...` continuation lines are not."""
    return [line.strip() for line in statement.splitlines()
            if line[:1] == "." and not line.startswith("...")]


def check_repl_dot_commands(statement: str) -> None:
    """Raise ValueError for a dot-command line that robotcode's REPL does not know or cannot tell apart."""
    for line in _dot_lines(statement):
        word, _, rest = line[1:].partition(" ")
        word = word.lower()
        if not word:
            continue
        matches = _resolve(word)
        if len(matches) == 1:
            continue
        session = ", ".join(f".{n}" for n in list(REPL_DOT_COMMANDS)[:9])
        listing = f"Session dot-commands: {session} (`.help` lists the debugger ones)."
        if len(matches) > 1:
            raise ValueError(f"`.{word}` is ambiguous: it matches {', '.join('.' + m for m in matches)}. Nothing was sent. "
                             + listing)
        target = _DOT_MISTAKES.get(word)
        arg = rest.strip()
        if target == "doc":
            fix = (f" For a library's keywords send `.doc {arg or '<library>'}` (one keyword: `.kw <name>`); to import it, "
                   f"send `Import Library    {arg or '<library>'}`.")
        elif target:
            fix = f" Use `.{target}{' ' + arg if arg else ''}`."
        else:
            fix = ""
        raise ValueError(f"`.{word}` is not a REPL dot-command, so nothing was sent.{fix} {listing}")


def check_hash_arguments(statement: str) -> None:
    """Raise ValueError when a keyword argument starts with `#`, which Robot Framework reads as a comment."""
    for line in statement.splitlines():
        text = line.strip()
        if not text or text.startswith(("#", ".")):
            continue
        for token in _SEPARATOR.split(text)[1:]:
            if _HASH_ARGUMENT.match(token):
                word = token.split()[0]
                ident = word[1:]
                raise ValueError(
                    f"`{word}` in `{text}` starts with `#`, and Robot Framework reads everything from a `#` after a "
                    f"separator as a comment, so the keyword would run without that argument. Nothing was sent. For a "
                    f"CSS id use `css={word}` or `id={ident}`; for a literal `#` escape it as `\\{word}`."
                )
