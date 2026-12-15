"""Stateless `robotcode -f json session` runner for `rf_repl` and `rf_debug`."""

from __future__ import annotations

import json
import logging
import re
import shlex
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field

from robotmcp.config import ResolvedMode, ServerConfig, ShellKind
from robotmcp.hints import Hint, HintContext, HintEngine
from robotmcp.runner.cli_runner import (
    CliRunner,
    _longname_flag,
    client_instruction,
    truncate_text,
)
from robotmcp.runner import output_files
from robotmcp.runner.concise import (
    CutValue,
    can_name,
    concise_output,
    cut_values,
    find_in_snapshot,
    last_echo_index,
    last_snapshot,
    parse_entries,
    replace_entries,
)
from robotmcp.runner.environment import missing_robotcode_instruction
from robotmcp.runner.keyword_index import KeywordIndex, candidate_libraries
from robotmcp.runner.process import run_process
from robotmcp.runner.send_checks import check_hash_arguments, check_repl_dot_commands
from robotmcp.runner.shell_escape import build_agent_env, format_cli_batch, format_cli_command

logger = logging.getLogger(__name__)

_BARE_DEBUG_DOT_COMMANDS = {
    "c",
    "continue",
    "n",
    "next",
    "s",
    "step",
    "o",
    "out",
    "w",
    "where",
    "l",
    "list",
    "vars",
    "abort",
    "q",
    "quit",
    "exit",
}

# Run exit codes that mean the session did not run normally, whatever the payload says.
_RUN_EXIT_STATUS = {252: "error", 253: "aborted"}

_NO_KEYWORD = re.compile(r"No keyword with name '(?P<kw>[^']+)' found")


def _normalize_debug_command(command: str) -> str:
    """Normalize bare pdb-style debugger commands ('c', 'n', 's', 'where', 'vars --user') to robotcode dot-commands."""
    stripped = command.strip()
    if not stripped or stripped.startswith((".", "!")):
        return command
    first_word = stripped.split()[0].lower()
    if stripped.lower() in _BARE_DEBUG_DOT_COMMANDS or (
        first_word in {"vars", "break", "clear", "list"} and "  " not in stripped
    ):
        return f".{stripped}"
    return command


def split_debug_batch(command: str, *, repl: bool = False) -> list[str]:
    """Split a multi-line debug (or, with `repl`, REPL) `send` into parts `robotcode session send` can run.

    In a debug session keyword lines batch like in the REPL (in order, stop at the first failure), but a
    debugger command inside a batch is run as a keyword (`No keyword with name '.vars --user' found`). So
    consecutive keyword lines - including indented block bodies - stay one part, and every debugger command
    (`.vars`, `.where`, or a bare `where` / `c` that `_normalize_debug_command` turns into one) is its own part.
    The REPL refuses dot-commands inside a batch (`Dot-commands can only be sent on their own.`), so there every
    line starting with `.` (`.kw`, `.doc`, `.vars`) is its own part; bare words stay keywords.
    """
    parts: list[str] = []
    keywords: list[str] = []
    for line in command.splitlines():
        if not line.strip():
            continue
        head = line.lstrip() if repl else _normalize_debug_command(line).lstrip()
        if not line[:1].isspace() and head.startswith((".",) if repl else (".", "!")):
            if keywords:
                parts.append("\n".join(keywords))
                keywords = []
            parts.append(line.strip())
        else:
            keywords.append(line)
    if keywords:
        parts.append("\n".join(keywords))
    return parts


ReplAction = Literal[
    "start",
    "send",
    "find",
    "wait",
    "status",
    "result",
    "interrupt",
    "list",
    "save",
    "stop",
]

CONCISE_ACTIONS = ("send", "wait", "result")  # the actions whose output is a session's console text
SNAPSHOT_SESSIONS = 64  # REPL sessions whose last full snapshot `find` can search (least recently used dropped)
ASSIGN_TO_SAVE = ("(rf-mcp: the REPL shows this value cut. To have it saved in full to a file, assign it to a variable "
                  "(`${value}=    <keyword> ...`) or send the keyword as the last line.)")

DebugAction = Literal[
    "start",
    "send",
    "wait",
    "status",
    "result",
    "interrupt",
    "list",
    "stop",
]


class SessionResult(BaseModel):
    """Structured response from a `robotcode session` operation (`repl` or `debug`)."""

    mode: ResolvedMode
    kind: Literal["repl", "debug"]
    action: str
    session_id: str | None = None
    status: str | None = None
    output: str = ""
    exit_code: int | None = None
    run_exit_code: int | None = None
    sessions: list[dict[str, Any]] | None = None
    command: list[str]
    shell_command: str | None = None
    fallback_command: str | None = None
    one_shot: bool | None = None
    hints: list[Hint] = Field(default_factory=list)
    output_files: list[str] | None = None  # saved output (repl-output-files), absolute paths in output order
    warning: str | None = None
    instruction: str | None = None

    def to_response(self) -> dict[str, Any]:
        """Return the tool response without empty fields (and without `command` after a passed server-mode call)."""
        out = self.model_dump(exclude_none=True)
        if not out.get("hints"):
            out.pop("hints", None)
        if self.mode == "server" and self.status == "passed":
            out.pop("command", None)
        return out


_DOT_ARG_NEEDS_QUOTES = re.compile(r"[\s'\"]")


def quote_dot_arg(value: str) -> str:
    """Quote one argument of a REPL dot command for robotcode's tokenizer.

    robotcode splits dot-command arguments with `shlex` in POSIX mode with escapes switched off, so backslashes
    (Windows paths) stay literal: quotes group, and adjacent quoted segments join. A value without whitespace or
    quotes goes bare; otherwise it is double-quoted, and each `"` is written as `"'"'"` (close, a single-quoted `"`,
    reopen).
    """
    if value and not _DOT_ARG_NEEDS_QUOTES.search(value):
        return value
    return '"' + value.replace('"', "\"'\"'\"") + '"'


def format_dot_save_command(
    save_path: str,
    *,
    test_name: str | None = None,
    append: bool = False,
    keep_failed: bool = False,
) -> str:
    """Format a `.save [-a] [--keep-failed] [-t <name>] <path>` REPL dot command."""
    parts = [".save"]
    if append:
        parts.append("-a")
    if keep_failed:
        parts.append("--keep-failed")
    if test_name:
        parts.extend(["-t", quote_dot_arg(test_name)])
    parts.append(quote_dot_arg(save_path))
    return " ".join(parts)


SESSION_STOP = "When the work is done, also after a failure, stop the session with rf_{kind} action='stop' and its id."
REPL_NEEDS_LIVE_SHELL = (
    "A REPL session needs a shell that keeps background processes alive between commands; if a later command says "
    "`No session '<id>' is open`, write the steps into a `.robot` file and use `rf_run` instead."
)
DEBUG_FALLBACK_RULE = (
    "Use `fallback_command` only after the start failed with `Can't create the files of the session`, or a command for "
    "this session said `No session '<id>' is open`; before giving up on a session id, check it with "
    "`robotcode session list`. `fallback_command` is a one-shot run that prints the stop location, source and "
    "variables, then ends. Report only what its output shows; do not start servers, detach processes or otherwise "
    "escape the sandbox to keep a session alive."
)
SEND_FAILURE_REPORT = (
    "If it fails (exit code 1), call `rf_report` with operation='{kind}', its exit_code and output for the hints."
)


def session_client_instruction(kind: str, action: str, *, has_fallback: bool = False) -> str:
    """The client-mode instruction of a `robotcode session` command, by session kind and action."""
    if action == "start":
        parts = [DEBUG_FALLBACK_RULE] if has_fallback else ([REPL_NEEDS_LIVE_SHELL] if kind == "repl" else [])
        return client_instruction(*parts, SESSION_STOP.format(kind=kind))
    if action == "send":
        live = [REPL_NEEDS_LIVE_SHELL] if kind == "repl" else []
        return client_instruction(*live, SEND_FAILURE_REPORT.format(kind=kind))
    return client_instruction()


def _dot_save_path(statement: str | None) -> str | None:
    """The file of a one-line `.save [-a] [--keep-failed] [-t <name>] <path>` send, None for any other statement.
    robotcode splits dot-command arguments with POSIX `shlex` without escapes (see `quote_dot_arg`)."""
    text = (statement or "").strip()
    if "\n" in text or not re.match(r"^\.save(\s|$)", text):
        return None
    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.escape = ""
    try:
        tokens = list(lexer)[1:]
    except ValueError:
        return None
    paths = [t for i, t in enumerate(tokens) if not t.startswith("-") and (i == 0 or tokens[i - 1] != "-t")]
    return paths[-1] if paths else None


class SessionRunner:
    """Drives `robotcode -f json session` for multi-turn `repl` and `debug` workflows."""

    def __init__(
        self,
        config: ServerConfig,
        cli_runner: CliRunner | None = None,
        hint_engine: HintEngine | None = None,
    ) -> None:
        self.config = config
        self.cli_runner = cli_runner or CliRunner(config, hint_engine)
        self._single_sends: dict[str, int] = {}  # REPL session id -> passed one-line sends in a row
        self._session_roots: set[Path] = set()  # every root a session was started in, stopped on shutdown
        self._snapshots: OrderedDict[str, str] = OrderedDict()  # REPL session id -> its last full aria snapshot
        self._files_bases: dict[str, Path] = {}  # session id -> <output folder>/rf-mcp, set at start
        self._swept_bases: dict[Path, str | Path | None] = {}  # every <output folder>/rf-mcp seen -> its project root
        self.keyword_index = KeywordIndex()  # which installed library provides a keyword (import on a miss)

    def _batching_nudge(self, res: SessionResult, statement: str | None) -> SessionResult:
        """After 3 passed one-line keyword sends in a row (and every 10th after), say to batch the next steps.

        Weak models ignore the batching advice in the tool description (and Codex never shows it): the 2026-11-07
        Codex/GPT-5.6-Luna web run made 27 one-line sends. The nudge travels in the response, which every client shows.
        """
        if res.mode != "server" or not res.session_id:
            return res
        lines = [ln for ln in (statement or "").splitlines() if ln.strip()]
        if res.status != "passed" or len(lines) != 1 or lines[0].lstrip().startswith((".", "!")):
            self._single_sends[res.session_id] = 0
            return res
        n = self._single_sends.get(res.session_id, 0) + 1
        self._single_sends[res.session_id] = n
        if n == 3 or (n > 3 and n % 10 == 0):
            nudge = (f"{n} one-line sends in a row: send the next known steps together, one keyword per line "
                     "(they run in order and stop at the first failure).")
            return res.model_copy(update={"instruction": f"{res.instruction} {nudge}" if res.instruction else nudge})
        return res

    def _build_session_prefix(
        self,
        *,
        root: str | Path | None = None,
        profile: str | None = None,
        json_format: bool = True,
        mode: str | None = None,
    ) -> list[str]:
        return self.cli_runner.build_global_args(
            root=root, profile=profile, json_format=json_format, mode=mode
        ) + ["session"]

    def _timeouts(
        self, timeout_seconds: int | None, idle_timeout_minutes: int | None
    ) -> tuple[int, int]:
        return (
            timeout_seconds
            if timeout_seconds is not None
            else self.config.session_command_timeout_seconds,
            idle_timeout_minutes
            if idle_timeout_minutes is not None
            else self.config.session_idle_timeout_minutes,
        )

    @staticmethod
    def _common_tail(
        args: list[str],
        action: str,
        *,
        session_id: str | None,
        timeout: int,
        stop_scope: str,
    ) -> list[str]:
        if action == "wait":
            if not session_id:
                raise ValueError(f"`session_id` is required for action='{action}'.")
            args.extend([action, "--timeout", str(timeout), session_id])
            return args
        if action in ("status", "result", "interrupt"):
            if not session_id:
                raise ValueError(f"`session_id` is required for action='{action}'.")
            args.extend([action, session_id])
            return args
        if action == "list":
            args.append("list")
            return args
        if action == "stop":
            args.append("stop")
            if stop_scope == "project":
                args.append("--project")
            elif stop_scope == "all":
                args.append("--all")
            elif session_id:
                args.append(session_id)
            else:
                args.append("--project")
            return args
        raise ValueError(f"Unsupported session action: {action}")

    def build_repl_args(
        self,
        action: ReplAction = "start",
        *,
        session_id: str | None = None,
        statement: str | None = None,
        save_path: str | None = None,
        test_name: str | None = None,
        append: bool = False,
        keep_failed: bool = False,
        variables: Sequence[str] | None = None,
        variable_files: Sequence[str] | None = None,
        source: str | None = None,
        timeout_seconds: int | None = None,
        idle_timeout_minutes: int | None = None,
        stop_scope: Literal["id", "project", "all"] = "id",
        root: str | Path | None = None,
        profile: str | None = None,
        mode: str | None = None,
    ) -> list[str]:
        """Build `robotcode [-r <root>] [-p <prof>] [-f json] session ...` args for `rf_repl`."""
        timeout, idle = self._timeouts(timeout_seconds, idle_timeout_minutes)
        use_json = action not in ("interrupt", "stop")
        args = self._build_session_prefix(
            root=root, profile=profile, json_format=use_json, mode=mode
        )

        if action == "start":
            args.extend(
                ["start", "repl", "--idle-timeout", str(idle), "--timeout", str(timeout)]
            )
            for v in variables or []:
                args.extend(["-v", v])
            for vf in variable_files or []:
                args.extend(["-V", vf])
            if source:
                args.extend(["-s", source])
            return args

        if action == "save":
            if not session_id:
                raise ValueError("`session_id` is required for action='save'.")
            if not save_path:
                raise ValueError("`save_path` is required for action='save'.")
            dot_cmd = format_dot_save_command(
                save_path, test_name=test_name, append=append, keep_failed=keep_failed
            )
            args.extend(["send", "--timeout", str(timeout), session_id, dot_cmd])
            return args

        if action == "send":
            if not session_id:
                raise ValueError("`session_id` is required for action='send'.")
            if statement is None:
                raise ValueError("`statement` is required for action='send'.")
            args.extend(["send", "--timeout", str(timeout), session_id, statement])
            return args

        return self._common_tail(
            args, action, session_id=session_id, timeout=timeout, stop_scope=stop_scope
        )

    def build_debug_args(
        self,
        action: DebugAction = "start",
        *,
        session_id: str | None = None,
        command: str | None = None,
        by_longname: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        by_test_metadata: Sequence[str] | None = None,
        breakpoints: Sequence[str] | None = None,
        stop_on_entry: bool = False,
        no_break_on_exception: bool = False,
        break_on_all_exceptions: bool = False,
        break_on_failed_test: bool = False,
        break_on_failed_suite: bool = False,
        keep_outputs: bool = False,
        variables: Sequence[str] | None = None,
        paths: Sequence[str] | None = None,
        timeout_seconds: int | None = None,
        idle_timeout_minutes: int | None = None,
        stop_scope: Literal["id", "project", "all"] = "id",
        root: str | Path | None = None,
        profile: str | None = None,
        mode: str | None = None,
    ) -> list[str]:
        """Build `robotcode [-r <root>] [-p <prof>] [-f json] session ...` args for `rf_debug`."""
        timeout, idle = self._timeouts(timeout_seconds, idle_timeout_minutes)
        use_json = action not in ("interrupt", "stop")
        args = self._build_session_prefix(
            root=root, profile=profile, json_format=use_json, mode=mode
        )

        if action == "start":
            args.extend(
                ["start", "debug", "--idle-timeout", str(idle), "--timeout", str(timeout)]
            )
            args.extend(
                self._debug_run_options(
                    by_longname=by_longname,
                    include_tags=include_tags,
                    exclude_tags=exclude_tags,
                    by_test_metadata=by_test_metadata,
                    breakpoints=breakpoints,
                    stop_on_entry=stop_on_entry,
                    no_break_on_exception=no_break_on_exception,
                    break_on_all_exceptions=break_on_all_exceptions,
                    break_on_failed_test=break_on_failed_test,
                    break_on_failed_suite=break_on_failed_suite,
                    keep_outputs=keep_outputs,
                    variables=variables,
                )
            )
            return self.cli_runner.add_paths(args, paths, mode=mode)

        if action == "send":
            if not session_id:
                raise ValueError("`session_id` is required for action='send'.")
            if command is None:
                raise ValueError("`command` is required for action='send'.")
            args.extend(
                ["send", "--timeout", str(timeout), session_id, _normalize_debug_command(command)]
            )
            return args

        return self._common_tail(
            args, action, session_id=session_id, timeout=timeout, stop_scope=stop_scope
        )

    @staticmethod
    def _debug_run_options(
        *,
        by_longname: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        by_test_metadata: Sequence[str] | None = None,
        breakpoints: Sequence[str] | None = None,
        stop_on_entry: bool = False,
        no_break_on_exception: bool = False,
        break_on_all_exceptions: bool = False,
        break_on_failed_test: bool = False,
        break_on_failed_suite: bool = False,
        keep_outputs: bool = False,
        variables: Sequence[str] | None = None,
    ) -> list[str]:
        """Options shared by `session start debug` and `robot-debug` (real `robot-debug` flags only)."""
        opts: list[str] = []
        if not keep_outputs:
            opts.extend(["--output", "NONE", "--log", "NONE", "--report", "NONE"])
        if stop_on_entry:
            opts.append("--stop-on-entry")
        if no_break_on_exception:
            opts.append("--no-break-on-exception")
        if break_on_all_exceptions:
            opts.append("--break-on-all-exceptions")
        if break_on_failed_test:
            opts.append("--break-on-failed-test")
        if break_on_failed_suite:
            opts.append("--break-on-failed-suite")
        for bp in breakpoints or []:
            opts.extend(["--break", bp])
        for ln in by_longname or []:
            opts.extend([_longname_flag(ln), ln])
        for tag in include_tags or []:
            opts.extend(["-i", tag])
        for tag in exclude_tags or []:
            opts.extend(["-e", tag])
        for btm in by_test_metadata or []:
            opts.extend(["-btm", btm])
        for v in variables or []:
            opts.extend(["-v", v])
        return opts

    def _build_debug_fallback(
        self,
        *,
        shell: ShellKind,
        root: str | Path | None,
        profile: str | None,
        paths: Sequence[str] | None,
        run_options: Sequence[str],
    ) -> str:
        """One-shot `robot-debug --plain` run for agent shells that kill background sessions."""
        dbg_args = self.cli_runner.build_global_args(
            root=root, profile=profile, json_format=False, mode="client"
        ) + ["robot-debug", "--plain", *run_options]
        self.cli_runner.add_paths(dbg_args, paths, mode="client")
        return format_cli_command(
            dbg_args,
            shell=shell,
            stdin_lines=[".where", ".list", ".vars --user", ".abort"],
        )

    def _execute_session_cmd(
        self,
        args: Sequence[str],
        *,
        kind: Literal["repl", "debug"],
        action: str,
        session_id: str | None = None,
        hint_keyword: str = "",
        root: str | Path | None = None,
        mode_override: str | None = None,
        shell: ShellKind | None = None,
        timeout_seconds: int = 120,
        concise: bool = False,
        save_output: bool = True,
        fallback_command: str | None = None,
    ) -> SessionResult:
        mode = self.config.resolved_mode(mode_override)
        cmd_list = list(args)

        if mode == "client":
            effective_shell = shell or self.config.default_shell
            instruction_text = session_client_instruction(kind, action, has_fallback=bool(fallback_command))
            return SessionResult(
                mode="client",
                kind=kind,
                action=action,
                session_id=session_id,
                command=cmd_list,
                shell_command=format_cli_command(cmd_list, shell=effective_shell),
                fallback_command=fallback_command,
                one_shot=True if fallback_command else None,
                instruction=instruction_text,
            )

        resolved_root = self.config.resolve_root(root)
        exec_cmd, environment = self.cli_runner.robotcode_command(cmd_list, resolved_root)
        if action == "start":
            self._session_roots.add(resolved_root)

        outcome = run_process(
            exec_cmd,
            cwd=str(resolved_root),
            env=build_agent_env(),
            timeout_seconds=timeout_seconds,
        )
        if outcome.status == "error":
            return SessionResult(
                mode="server",
                kind=kind,
                action=action,
                session_id=session_id,
                status="error",
                output=outcome.error or "",
                command=cmd_list,
                warning=environment.warning,
                instruction=missing_robotcode_instruction(resolved_root, environment, self.cli_runner.environments),
            )
        if outcome.status == "timeout":
            return SessionResult(
                mode="server",
                kind=kind,
                action=action,
                session_id=session_id,
                status="timeout",
                output=(outcome.stdout or outcome.stderr).lstrip("﻿"),
                command=cmd_list,
                instruction=(
                    f"The `robotcode session {action}` call did not return within {timeout_seconds} s and was "
                    "stopped. The session itself may still be running: check it with action='status', collect "
                    "output with action='wait', or end it with action='stop'."
                ),
            )

        stdout = outcome.stdout.lstrip("﻿")
        stderr = outcome.stderr.lstrip("﻿")
        returncode = outcome.returncode

        resolved_sid = session_id
        status_str: str | None = None
        output_text = stdout
        run_exit_code: int | None = None
        sessions_list: list[dict[str, Any]] | None = None

        if "-f" in cmd_list and "json" in cmd_list and stdout.strip():
            try:
                payload = json.loads(stdout)
                if isinstance(payload, dict):
                    if payload.get("id"):
                        resolved_sid = str(payload["id"])
                    if "status" in payload:
                        status_str = str(payload["status"])
                    elif "state" in payload:
                        status_str = str(payload["state"])
                    if payload.get("output") is not None:
                        output_text = str(payload["output"])
                    if payload.get("exit_code") is not None:
                        run_exit_code = int(payload["exit_code"])
                elif isinstance(payload, list):
                    sessions_list = payload
                    status_str = "ok"
            except json.JSONDecodeError:
                pass

        if status_str is None:
            if returncode == 0:
                status_str = "stopped" if action == "stop" else "passed"
            elif returncode == 124:
                status_str = "running"
            elif returncode in _RUN_EXIT_STATUS:
                status_str = _RUN_EXIT_STATUS[returncode]
            else:
                status_str = "failed"
        if run_exit_code in _RUN_EXIT_STATUS:
            status_str = _RUN_EXIT_STATUS[run_exit_code]

        if stderr and not output_text:
            output_text = stderr
        elif stderr and returncode != 0:
            output_text = f"{output_text}\n{stderr}".strip()

        hints: list[Hint] = []
        if (
            returncode not in (0, 124)
            or status_str in ("failed", "error", "aborted")
            or "[ FAIL ]" in output_text
            or "[ ERROR ]" in output_text
        ):
            hints = self.cli_runner.hints_for(resolved_root).diagnose(
                HintContext(keyword=hint_keyword or action, error_text=output_text or stderr),
                kind="session",
            )

        instruction: str | None = None
        if returncode == 124 or status_str == "running":
            instruction = (
                f"Session '{resolved_sid}' is still running after timeout. "
                f"Call with action='wait' and session_id='{resolved_sid}' to collect remaining output, "
                f"or action='interrupt' to cancel/pause."
            )
        elif status_str == "error" and run_exit_code == 252:
            instruction = (
                "The run could not start (robot exit code 252: invalid options or no tests selected). "
                "Read `output`, fix the selection or options, and start again."
            )

        if kind == "repl" and action in CONCISE_ACTIONS and resolved_sid:
            self._remember_snapshot(resolved_sid, output_text)
        saved: list[Path] = []
        save_errors: list[str] = []
        if concise:
            files = self.session_files(resolved_sid, resolved_root) if save_output else None

            def saver(text: str, kind_: str | None) -> Path | None:
                try:
                    path = files.save(text, kind_)  # type: ignore[union-attr]
                except OSError as exc:
                    save_errors.append(str(exc))
                    return None
                saved.append(path)
                return path

            output_text = concise_output(output_text, passed=status_str == "passed",
                                         saver=saver if files is not None else None)
        output_text, cut = truncate_text(output_text, self.config.max_output_chars)
        if cut:
            if (hint_keyword or "").lstrip().startswith(".doc"):
                cut += " For one keyword use `.kw <name>`, or rf_doc action='keywords' with name patterns."
            instruction = f"{instruction} {cut}" if instruction else cut

        if saved:
            hint = output_files.search_hint()
            instruction = f"{instruction} {hint}" if instruction else hint
        file_warning = (f"rf-mcp could not save long output to a file ({save_errors[0]}); it is shown inline."
                        if save_errors else None)
        return SessionResult(
            mode="server",
            kind=kind,
            action=action,
            session_id=resolved_sid,
            status=status_str,
            output=output_text,
            exit_code=returncode,
            run_exit_code=run_exit_code,
            sessions=sessions_list,
            command=cmd_list,
            hints=hints,
            output_files=[str(p) for p in saved] or None,
            warning=" ".join(w for w in (environment.warning, self.cli_runner.hints_warning(resolved_root), file_warning)
                             if w) or None,
            instruction=instruction,
        )

    def _files_base(self, root: str | Path | None, profile: str | None = None) -> Path:
        """`<output folder>/rf-mcp` of a project: robotcode's output folder (default `results`) and rf-mcp's folder."""
        resolved_root = self.config.resolve_root(root)
        folder: Path | None = None
        try:
            settings = self.cli_runner.project_settings(resolved_root, profile)
            folder = settings.output_folder(resolved_root) if settings else None
        except Exception:  # the settings are an optimisation of the default; a failure falls back to it
            logger.info("could not read the output folder of %s", resolved_root, exc_info=True)
        return (folder or resolved_root / "results") / output_files.FOLDER

    def session_files(self, session_id: str | None, root: str | Path | None) -> output_files.SessionFiles | None:
        """The saved-output store of a server-mode session, or None when output files are off or there is no id."""
        if not session_id or not self.config.saves_output_files:
            return None
        base = self._files_bases.get(session_id)
        if base is None:
            base = self._files_bases[session_id] = self._files_base(root)
            self._swept_bases.setdefault(base, root)
        return output_files.SessionFiles(base, session_id)

    def _session_started(self, res: SessionResult, root: str | Path | None, profile: str | None) -> None:
        """Remember where the new session saves output, and remove folders of sessions that ended without a stop."""
        if res.mode != "server" or not res.session_id or not self.config.saves_output_files:
            return
        base = self._files_bases[res.session_id] = self._files_base(root, profile)
        self._swept_bases[base] = root
        self._sweep(base, root)

    def _session_stopped(self, session_id: str | None, stop_scope: str, root: str | Path | None,
                         mode_override: str | None) -> None:
        """Remove the saved output of a stopped session, or of every session of the project (or server) for a wider
        stop. Only folders this server knows are removed here; `_swept` removes the rest after the stop."""
        if self.config.resolved_mode(mode_override) != "server":
            return
        if stop_scope == "id":
            ids = [session_id] if session_id in self._files_bases else []
        else:
            resolved_root = self.config.resolve_root(root)
            ids = [sid for sid, base in self._files_bases.items()
                   if stop_scope == "all" or base.is_relative_to(resolved_root)]
        for sid in ids:
            output_files.SessionFiles(self._files_bases.pop(sid), sid).remove()

    def _swept(self, res: SessionResult) -> None:
        """After a stop: remove the saved output of every session that has ended, in each output folder this server
        has seen (a session stopped by id that an earlier run of the server started, or one that ended idle)."""
        if res.mode == "server" and self.config.saves_output_files:
            for base, root in list(self._swept_bases.items()):
                self._sweep(base, root)

    def sweep_output_files(self) -> None:
        """At server start: remove the saved output that sessions of an earlier run of the server left in the startup
        project (the server stopped without stopping them, or crashed)."""
        if self.config.resolved_mode() != "server" or not self.config.saves_output_files:
            return
        try:
            base = self._files_base(None)
        except Exception:  # noqa: BLE001 - a clean-up must not stop the server
            logger.info("could not find the output folder of the startup project", exc_info=True)
            return
        self._swept_bases.setdefault(base, None)
        self._sweep(base, None)

    def _sweep(self, base: Path, root: str | Path | None) -> None:
        """Remove the session folders under `base` whose session robotcode no longer lists (output_files.sweep). Asks
        robotcode only when there is a folder to check."""
        try:
            if not base.is_dir() or not any(p.is_dir() for p in base.iterdir()):
                return
            removed = output_files.sweep(base, self._live_session_ids(root))
        except OSError:
            logger.info("could not sweep %s", base, exc_info=True)
            return
        for folder in removed:
            self._files_bases.pop(folder.name, None)

    def _live_session_ids(self, root: str | Path | None) -> set[str] | None:
        """The ids of the sessions robotcode lists (those of every project), or None when it could not list them."""
        try:
            res = self.run_repl("list", root=root, mode_override="server")
        except Exception:  # noqa: BLE001 - None falls back to the age of the folders
            logger.info("could not list the robotcode sessions", exc_info=True)
            return None
        if res.status != "ok" or res.sessions is None:
            return None
        return {str(s["id"]) for s in res.sessions if isinstance(s, dict) and s.get("id")}

    def _remember_snapshot(self, session_id: str, output: str) -> None:
        snapshot = last_snapshot(output)
        if snapshot is None:
            return
        self._snapshots[session_id] = snapshot
        self._snapshots.move_to_end(session_id)
        while len(self._snapshots) > SNAPSHOT_SESSIONS:
            self._snapshots.popitem(last=False)

    def find_snapshot(self, session_id: str | None, query: str | None, mode_override: str | None = None) -> SessionResult:
        """`rf_repl action="find"`: search the session's last full snapshot; runs nothing in the session."""
        if self.config.resolved_mode(mode_override) != "server":
            raise ValueError("action='find' searches the snapshots the server received, so it needs server mode. In "
                             "client mode, scope `Get Aria Snapshot` to the form or section instead.")
        if not session_id or not query or not query.strip():
            raise ValueError("action='find' needs session_id and the text or regular expression to find in `statement`.")
        snapshot = self._snapshots.get(session_id)
        if snapshot is None:
            raise ValueError(f"Session '{session_id}' has returned no snapshot yet. Send `Get Aria Snapshot    <locator>` "
                             "for the form or section first (for example `id=<form id>` or `css=form`), then find in it.")
        self._snapshots.move_to_end(session_id)
        found, hits = find_in_snapshot(snapshot, query)
        found, cut = truncate_text(found, self.config.max_output_chars)
        lines = snapshot.count("\n") + 1
        note = (f"{hits} of the last snapshot's {lines} lines match." if hits else
                f"No line of the last snapshot ({lines} lines) matches {query.strip()!r}: try a shorter text, or take a "
                "new snapshot if the page changed.")
        return SessionResult(mode="server", kind="repl", action="find", session_id=session_id,
                             status="passed" if hits else "not_found", output=found, command=[],
                             instruction=f"{note} {cut}".strip() if cut else note)

    def _ensure_output_dir(self, root: str | Path | None, profile: str | None, mode_override: str | None) -> None:
        """Create the output folder robotcode resolves (its default is `results`) before a server-mode session starts.

        `robot` creates it when it writes output.xml, but a REPL writes none and `rf_debug` runs with
        `--output NONE`, so `${OUTPUT DIR}` may not exist: Browser's `New Browser` then fails to write
        playwright-log.txt there.
        """
        if self.config.resolved_mode(mode_override) != "server":
            return
        resolved_root = self.config.resolve_root(root)
        settings = self.cli_runner.project_settings(resolved_root, profile)
        output_dir = settings.output_folder(resolved_root) if settings else None
        if output_dir is None:
            return
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.info("could not create the output directory %s: %s", output_dir, exc)

    def run_repl(
        self,
        action: ReplAction = "start",
        *,
        session_id: str | None = None,
        statement: str | None = None,
        save_path: str | None = None,
        test_name: str | None = None,
        append: bool = False,
        keep_failed: bool = False,
        variables: Sequence[str] | None = None,
        variable_files: Sequence[str] | None = None,
        source: str | None = None,
        timeout_seconds: int | None = None,
        idle_timeout_minutes: int | None = None,
        stop_scope: Literal["id", "project", "all"] = "id",
        root: str | Path | None = None,
        profile: str | None = None,
        mode_override: str | None = None,
        shell: ShellKind | None = None,
    ) -> SessionResult:
        """Execute or synthesize a `robotcode session` REPL action."""
        if action == "find":
            return self.find_snapshot(session_id, statement, mode_override)
        if action == "stop" and session_id:
            self._snapshots.pop(session_id, None)
        if action == "stop":
            self._session_stopped(session_id, stop_scope, root, mode_override)
        if action == "send" and statement:
            check_repl_dot_commands(statement)
            check_hash_arguments(statement)
        if action == "send" and statement and "\n" in statement.strip():
            parts = split_debug_batch(statement, repl=True)
            if len(parts) > 1:
                kw: dict[str, Any] = dict(
                    session_id=session_id, timeout_seconds=timeout_seconds, idle_timeout_minutes=idle_timeout_minutes,
                    root=root, profile=profile, mode_override=mode_override, shell=shell,
                )
                res = self._send_batch(parts, lambda part: self.run_repl("send", statement=part, **kw), shell)
                return self._batching_nudge(res, statement)
        args = self.build_repl_args(
            action,
            session_id=session_id,
            statement=statement,
            save_path=save_path,
            test_name=test_name,
            append=append,
            keep_failed=keep_failed,
            variables=variables,
            variable_files=variable_files,
            source=source,
            timeout_seconds=timeout_seconds,
            idle_timeout_minutes=idle_timeout_minutes,
            stop_scope=stop_scope,
            root=root,
            profile=profile,
            mode=mode_override,
        )
        if action == "start":
            self._ensure_output_dir(root, profile, mode_override)
        res = self._execute_session_cmd(
            args,
            kind="repl",
            action=action,
            session_id=session_id,
            hint_keyword=statement or action,
            root=root,
            mode_override=mode_override,
            shell=shell,
            timeout_seconds=(timeout_seconds or self.config.session_command_timeout_seconds) + 15,
            concise=action in CONCISE_ACTIONS,
        )
        if action == "start":
            self._session_started(res, root, profile)
        if action == "stop":
            self._swept(res)
        if action == "send" and statement and res.mode == "server" and res.status == "failed":
            res = self._import_on_miss(res, statement, dict(
                session_id=session_id, timeout_seconds=timeout_seconds, root=root, mode_override=mode_override,
                shell=shell))
        sid = res.session_id or session_id
        if res.mode == "server" and res.status == "passed" and sid:
            if action in ("send", "wait"):
                res = self._save_cut_values(res, root=root, timeout_seconds=timeout_seconds,
                                            mode_override=mode_override, shell=shell)
            saved_test = save_path if action == "save" else _dot_save_path(statement) if action == "send" else None
            if saved_test:
                self._strip_helpers(saved_test, sid, root)
        return self._batching_nudge(res, statement) if action == "send" else res

    def _save_cut_values(self, res: SessionResult, *, root: str | Path | None, timeout_seconds: int | None,
                         mode_override: str | None, shell: ShellKind | None) -> SessionResult:
        """Save the values a passed part shows cut (D3): its last `=>` value through `$_` and each cut assignment
        through `$name`, with one `Evaluate` line run in the session after the part. That line returns `$_`, so `${_}`
        keeps its value; its own output stays out of the response, and `.save` files lose it (`_strip_helpers`)."""
        files = self.session_files(res.session_id, root)
        cuts = cut_values(res.output) if files is not None else []
        if files is None or not cuts:
            return res
        last = last_echo_index(res.output)
        replacements: dict[int, list[str]] = {}
        targets: list[tuple[CutValue, Path]] = []
        warning: str | None = None
        try:
            for cut in cuts:
                if cut.name is None and cut.index != last:
                    replacements[cut.index] = [cut.shown, ASSIGN_TO_SAVE]
                elif cut.name is None or can_name(cut.name):
                    targets.append((cut, files.reserve()))
        except OSError as exc:
            warning = f"rf-mcp could not save long output to a file ({exc}); it is shown inline."
        saved: list[Path] = []
        if targets:
            helper = output_files.helper_statement([(cut.name, path) for cut, path in targets])
            args = self.build_repl_args("send", session_id=res.session_id, statement=helper,
                                        timeout_seconds=timeout_seconds, root=root, mode=mode_override)
            done = self._execute_session_cmd(
                args, kind="repl", action="send", session_id=res.session_id, hint_keyword=helper, root=root,
                mode_override=mode_override, shell=shell,
                timeout_seconds=(timeout_seconds or self.config.session_command_timeout_seconds) + 15,
                concise=False, save_output=False)
            echoes = [e.lines[0] for e in parse_entries(done.output) if e.kind == "echo"]
            for cut, path in targets:
                # `$_` is the cut echo only when the helper echoes the same value (a later keyword may have returned
                # None, which robotcode does not echo)
                if done.status != "passed" or (cut.name is None and (not echoes or echoes[-1] != cut.shown)):
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        logger.info("could not remove %s", path, exc_info=True)
                    if cut.name is None and done.status == "passed":
                        replacements[cut.index] = [cut.shown, ASSIGN_TO_SAVE]
                    continue
                try:
                    final = files.finish(path)
                    text = final.read_text(encoding="utf-8", errors="replace")
                except OSError as exc:
                    warning = f"rf-mcp could not save long output to a file ({exc}); it is shown inline."
                    continue
                prefix = "=> " if cut.name is None else cut.shown[: cut.shown.index(" = ") + 3]
                replacements[cut.index] = [*(prefix + output_files.head(text)).split("\n"),
                                           output_files.describe(text, final)]
                saved.append(final)
            if done.status != "passed":
                warning = ("rf-mcp could not save the cut values to files (its statement did not pass); they are "
                           "shown cut.")
        if not replacements and not warning:
            return res
        update: dict[str, Any] = {"output": replace_entries(res.output, replacements)}
        if saved:
            update["output_files"] = [*(res.output_files or []), *map(str, saved)]
            hint = output_files.search_hint()
            if hint not in (res.instruction or ""):
                update["instruction"] = f"{res.instruction} {hint}" if res.instruction else hint
        if warning:
            update["warning"] = f"{res.warning} {warning}" if res.warning else warning
        return res.model_copy(update=update)

    def _strip_helpers(self, saved_test: str, session_id: str, root: str | Path | None) -> None:
        """Remove rf-mcp's own statements from a test robotcode's `.save` wrote (D4)."""
        files = self.session_files(session_id, root)
        if files is None:
            return
        path = Path(saved_test)
        if not path.is_absolute():
            path = self.config.resolve_root(root) / path
        output_files.strip_helper_lines(path, files.folder)

    def _send_part(self, statement: str, *, session_id: str | None, timeout_seconds: int | None, root: str | Path | None,
                   mode_override: str | None, shell: ShellKind | None) -> SessionResult:
        """One REPL send without the checks, batching, import-on-miss and nudges of `run_repl` (used by them)."""
        args = self.build_repl_args("send", session_id=session_id, statement=statement, timeout_seconds=timeout_seconds,
                                    root=root, mode=mode_override)
        return self._execute_session_cmd(
            args, kind="repl", action="send", session_id=session_id, hint_keyword=statement, root=root,
            mode_override=mode_override, shell=shell,
            timeout_seconds=(timeout_seconds or self.config.session_command_timeout_seconds) + 15,
            concise=True)

    def keyword_providers(self, keyword: str, root: str | Path | None = None) -> list[str] | None:
        """The installed libraries that provide `keyword` (see keyword_index); None when that cannot be told."""
        from robotmcp.skills.catalog import catalog_entries  # the catalogue imports config and skills modules

        resolved_root = self.config.resolve_root(root)
        environments = self.cli_runner.environments
        env = environments.resolve(resolved_root)
        inventory = environments.installed_distributions(resolved_root)
        if not env.libraries_visible or env.interpreter is None or not inventory:
            return None
        libraries = candidate_libraries(
            inventory, ((lib.name, lib.package) for entry in catalog_entries(self.config) for lib in entry.libraries))
        return self.keyword_index.providers(keyword, interpreter=env.interpreter, libraries=libraries,
                                            fingerprint=tuple(sorted(inventory.items())), cwd=resolved_root)

    def _import_on_miss(self, res: SessionResult, statement: str, kw: dict[str, Any]) -> SessionResult:
        """After "No keyword with name 'X' found": import the one installed library that provides X and send the
        statement again once, or name the libraries when several provide it (D4).

        The whole send runs again, also lines before the failing one: they passed in the failed part, and robotcode's
        `.save` keeps only passed sends, so resending from the failing line on would leave them out of the saved test.
        """
        m = _NO_KEYWORD.search(res.output or "")
        if not m:
            return res
        keyword = m.group("kw")
        try:
            providers = self.keyword_providers(keyword, kw["root"])
        except Exception:  # an index that cannot be built leaves the plain failure and its hints
            logger.exception("Looking up the providers of %r failed", keyword)
            return res
        if not providers:
            return res
        if len(providers) > 1:
            names = ", ".join(providers)
            note = (f"'{keyword}' is a keyword of {names}, and none of them is imported in this session. Import the one "
                    f"you mean (`Import Library    {providers[0]}`) and put `Library    {providers[0]}` in the test's "
                    "*** Settings ***.")
            return res.model_copy(update={"instruction": " ".join(x for x in (note, res.instruction) if x)})
        library = providers[0]
        imported = self._send_part(f"Import Library    {library}", **kw)
        if imported.status != "passed":
            return res
        again = self._send_part(statement, **kw)
        note = (f"rf-mcp imported {library} for '{keyword}' and sent the statement again; `.save` writes the import as "
                f"`Library    {library}` in *** Settings ***.")
        return again.model_copy(update={"instruction": " ".join(x for x in (note, again.instruction) if x),
                                        "hints": again.hints})

    def run_debug(
        self,
        action: DebugAction = "start",
        *,
        session_id: str | None = None,
        command: str | None = None,
        by_longname: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        by_test_metadata: Sequence[str] | None = None,
        breakpoints: Sequence[str] | None = None,
        stop_on_entry: bool = False,
        no_break_on_exception: bool = False,
        break_on_all_exceptions: bool = False,
        break_on_failed_test: bool = False,
        break_on_failed_suite: bool = False,
        keep_outputs: bool = False,
        variables: Sequence[str] | None = None,
        paths: Sequence[str] | None = None,
        timeout_seconds: int | None = None,
        idle_timeout_minutes: int | None = None,
        stop_scope: Literal["id", "project", "all"] = "id",
        root: str | Path | None = None,
        profile: str | None = None,
        mode_override: str | None = None,
        shell: ShellKind | None = None,
    ) -> SessionResult:
        """Execute or synthesize a `robotcode session` debug action."""
        if action == "stop":
            self._session_stopped(session_id, stop_scope, root, mode_override)
        if action == "send" and command:
            check_hash_arguments(command)
        if action == "send" and command and "\n" in command.strip():
            parts = split_debug_batch(command)
            if len(parts) > 1:
                kw: dict[str, Any] = dict(
                    session_id=session_id, timeout_seconds=timeout_seconds, idle_timeout_minutes=idle_timeout_minutes,
                    root=root, profile=profile, mode_override=mode_override, shell=shell,
                )
                return self._send_batch(parts, lambda part: self.run_debug("send", command=part, **kw), shell)
        run_options: dict[str, Any] = dict(
            by_longname=by_longname,
            include_tags=include_tags,
            exclude_tags=exclude_tags,
            by_test_metadata=by_test_metadata,
            breakpoints=breakpoints,
            stop_on_entry=stop_on_entry,
            no_break_on_exception=no_break_on_exception,
            break_on_all_exceptions=break_on_all_exceptions,
            break_on_failed_test=break_on_failed_test,
            break_on_failed_suite=break_on_failed_suite,
            keep_outputs=keep_outputs,
            variables=variables,
        )
        args = self.build_debug_args(
            action,
            session_id=session_id,
            command=command,
            paths=paths,
            timeout_seconds=timeout_seconds,
            idle_timeout_minutes=idle_timeout_minutes,
            stop_scope=stop_scope,
            root=root,
            profile=profile,
            mode=mode_override,
            **run_options,
        )
        if action == "start":
            self._ensure_output_dir(root, profile, mode_override)
        fallback: str | None = None
        if action == "start" and self.config.resolved_mode(mode_override) == "client":
            fallback = self._build_debug_fallback(
                shell=shell or self.config.default_shell,
                root=root,
                profile=profile,
                paths=paths,
                run_options=self._debug_run_options(**run_options),
            )
        res = self._execute_session_cmd(
            args,
            kind="debug",
            action=action,
            session_id=session_id,
            hint_keyword=command or action,
            root=root,
            mode_override=mode_override,
            shell=shell,
            timeout_seconds=(timeout_seconds or self.config.session_command_timeout_seconds) + 15,
            concise=action in CONCISE_ACTIONS,
            fallback_command=fallback,
        )
        if action == "start":
            self._session_started(res, root, profile)
        if action == "stop":
            self._swept(res)
        return res

    def _send_batch(
        self, parts: list[str], send: Callable[[str], SessionResult], shell: ShellKind | None = None
    ) -> SessionResult:
        """Send the parts of a mixed REPL/debug batch in order; stop at the first part that does not pass."""
        results: list[SessionResult] = []
        for part in parts:
            res = send(part)
            results.append(res)
            if res.mode == "server" and res.status != "passed":
                break
        last = results[-1]
        if last.mode == "client":
            return last.model_copy(update={
                "shell_command": format_cli_batch([r.command for r in results], shell=shell or self.config.default_shell),
                "command": results[0].command,
            })
        output = "\n".join(f">>> {part.splitlines()[0]}{' ...' if chr(10) in part else ''}\n{r.output.rstrip()}"
                           for part, r in zip(parts, results))
        output, cut = truncate_text(output, self.config.max_output_chars)  # each part is capped, the sum too
        skipped = len(parts) - len(results)
        update: dict[str, Any] = {
            "output": output,
            "command": results[0].command,
            "hints": [h for r in results for h in r.hints],
            "output_files": [f for r in results for f in r.output_files or []] or None,
            "warning": " ".join(dict.fromkeys(r.warning for r in results if r.warning)) or None,
        }
        notes = [n for r in results if r.instruction for n in [r.instruction]]
        if cut:
            notes.append(cut)
        if skipped:
            notes.append(f"Stopped at the first failed part; the remaining {skipped} part(s) were not sent.")
        if notes:
            update["instruction"] = " ".join(dict.fromkeys(notes))
        return last.model_copy(update=update)

    def stop_project_sessions(self, root: str | Path | None = None) -> None:
        """Stop the open `robotcode session` instances of every project this server started one in (on shutdown)."""
        if self.config.resolved_mode() != "server":
            return
        roots: list[str | Path | None] = [root] if root is not None else [*sorted(self._session_roots), None]
        for project in dict.fromkeys(roots):
            try:
                self.run_repl("stop", stop_scope="project", root=project)
            except Exception:
                pass
