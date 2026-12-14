# Design

## Context

See proposal.md - Why. The relevant current state:

- **Sends.** `SessionRunner.run_repl` / `run_debug` build `robotcode session send` commands. A multi-line send is split into parts (`split_debug_batch`), each part is capped with `truncate_text(max_output_chars)`, and the merged output is capped again. The output is robotcode's console text: `[ LEVEL ] message` log lines, multi-line continuations, `[ FAIL ]`, and `=> <value>` echoes, which robotcode cuts to about 200 characters.
- **No help from robotcode.** robotcode 2.9.0.dev230's REPL has no option for a log level or for preloading libraries (`repl --help`: `-v`, `-V`, `-P`, `-k`, `-i`, `--show-prompt`).
- **Aliases.** `ArgumentAliases` middleware (`args.py`) already renames aliases before validation, for `rf_results` only.
- **Installed packages.** `EnvironmentResolver.installed_distributions(root)` lists the project environment's packages, and the skill catalogue maps distributions to library names.
- **Hints** are regex rules in `hints/builtin_rules.py`.

Spike, 2026-12-14, through rf-mcp 2.0's own `rf_repl` (`scratchpad/parity/spike/spike1.py`):

| measurement | result |
|---|---|
| session start / `Import Library Browser` / `New Browser` + `New Context` | 3.5 s / 1.3 s / 2.5 s |
| Tricentis vehicle form: `css=body` / `#insurance-form` / `css=main` | 3,336 / 1,497 / 76 characters (`main` holds only the header) |
| `depth=3/5/8` on SauceDemo, Tricentis, Widget Lab | no change (flat trees) |
| interactive-only filter, Tricentis `css=body` | 3,336 → 1,802 characters, 40/40 controls kept |
| hidden radio (`ideal-radio` span intercepts): input click / `role=radio` / label / `text="Male"` / `force=True` | fail 3 s / fail 3 s / pass 1 s / pass 1 s / pass 1 s (2 s timeout) |
| `Get Element Count    #make` | "expected 1 to 4 arguments, got 0" |
| 2.0 agent transcripts (502k REPL output characters) | 36% `[ INFO ]` lines (Clicks, Fills, browser launch JSON); 9% `=>` echoes |

## Goals / Non-Goals

**Goals:**
- Cut REPL/debug output per run by at least 30% and page-inspection characters by at least 40%, without hiding a control the agent needs.
- Remove the avoidable failed sends: missing import for a keyword only one library provides, `#` read as a comment, unknown dot-commands, alias names.
- Shorten failed-locator loops on styled inputs (hint to the label, text or `force`; short timeout while exploring).
- Make the improvement measurable: before and after in one harness sweep, with the same agents and tasks as the parity experiment.

**Non-Goals:**
- Changing robotcode. Upstream asks, such as a REPL log-level option or a preload option, are noted, not required.
- A server-side page model, element refs or `mode=ai` snapshots. The research did not verify that Browser can use the refs as selectors.
- Keeping one warm session per run, or a session pool. That is P3.
- Snapshot handling for SeleniumLibrary. `Get Source` HTML is out of scope here and covered by the output cap only.
- Comparing with 0.36 again. The experiment compares 2.0 before and after.

## Decisions

**D1. Concise output is a filter on each part's output, not a robotcode flag.**
- **How:** a pure function `concise_output(text, passed)` is applied to each part before the caps. It runs only for server-mode sends, and only when `output="concise"`.
  - On passed parts it drops `[ INFO ]` lines whose message matches a curated tuple of patterns. The tuple is seeded from the agent transcripts: Browser's "Clicks the element", "Fills the text", "Types the text", "Selects the option(s)", "Successfully created browser/context/page", "Starting Browser process", the launch-option JSON lines (`{"browser":`, `{'acceptDownloads':`), "JavaScript executed successfully", "Aria snapshot received successfully"; and SeleniumLibrary's "Clicking element", "Typing text", "Opening browser".
  - Every other line stays: warnings, errors, failures, `${var} = ` assignments, `Log` messages, and the `Aria Snapshot:` block.
- **Why:** robotcode can't lower the REPL log level. `Set Log Level    WARN` inside the session would also hide `Log` output and the snapshot, which is logged at INFO, while the `=>` echo cuts it to about 200 characters.
- **Alternative rejected:** dropping every INFO line. That loses `Log` output that the agent asked to see.

**D2. The echo is de-duplicated by prefix.**
- Drop a `=> '<repr>'` line when the repr's first 60 characters, unescaped, appear in an earlier log line of the same part. This catches the snapshot and any keyword that logs what it returns.
- Bare values (`=> 1`) are never dropped.

**D3. Snapshot reduction above 1,500 characters, with the full text kept for `find`.**
- **Parsing:** the `Aria Snapshot:` block runs from the log line to the next `[ LEVEL ]` or `=>` line. It is parsed into YAML-like lines.
- **Reduction:** above 1,500 characters, keep the lines whose role is interactive, landmark or heading (button, link, textbox, searchbox, checkbox, radio, combobox, listbox, option, spinbutton, slider, switch, tab, menuitem*, dialog, alert, form, group, radiogroup, heading, iframe, img with a name). Strip `[cursor=…]` and `[ref=…]` suffixes. Then append `(N text lines hidden: rf_repl action="find" statement="<text>" or output="full")`.
- **Refinements found while implementing,** on the Tricentis snapshot:
  - 9 of its textboxes have no accessible name; their label is the `- text:` line before them. A text line stays when it labels the next control (an unnamed control, or a container whose first child is a control, like the "Right Hand Drive" radios).
  - Of a list longer than 5 options, the first 4 and the selected ones stay, plus `- ... (N more options)`. The Make list alone has 17 options.
  - Kept lines are re-indented under their nearest kept ancestor, so radios whose `paragraph` parent was hidden do not look like options of the combobox above them.
  - Links with an empty name are dropped.
  - Result: 3,336 → 1,855 characters with 40/40 controls. A plain role filter gave 1,802 characters but left unlabeled textboxes.
- **Storage:** the unreduced text is stored per `session_id`, last one only, in a bounded dict on the runner (at most 64 sessions, LRU).
- **`find`** matches case-insensitively, as a substring or, when the text compiles as a regular expression and contains regex metacharacters, as a regex. It returns matches with ±2 lines of context, merged with `...` between gaps and capped by the output cap. No robotcode call is made.
- **Why 1,500:** the SauceDemo form (333 characters) and scoped forms (1,497) pass through untouched, so text needed for assertions stays visible on small scopes. Whole-page snapshots get reduced.
- **Alternative rejected:** `depth`. It did nothing on the tested pages and silently drops deep controls.

**D4. Import on miss, with a libdoc keyword index that is cached and built lazily.**
- **Trigger:** a server-mode REPL part fails with `No keyword with name '(?P<kw>[^']+)' found`.
- **Lookup:** look `kw`, normalized as Robot does (case and spaces), up in an index of installed libraries. The index maps keyword names to library names and is built at the first miss. Candidate libraries are the library names the skill catalogue knows for the installed distributions, plus the standard libraries. For each one, run `python -m robot.libdoc --format json <lib>` in the project environment.
- **Cache:** the index is cached per environment interpreter and the `installed_distributions` fingerprint.
- **Action:** if exactly one candidate library provides `kw` and `.imports` does not list it, send `Import Library    <lib>`, then the failed part again, once. Prefix the note `rf-mcp imported <lib> for '<kw>'`.
- **Ambiguous keyword:** for two or more candidates, add an instruction naming them and do nothing else.
- **Client mode:** untouched. It has no output to inspect.
- **Why not import at session start:** both web libraries are often installed (both are in the eval environment), they share 18 keyword names (`Go To`, `Get Text`, `Open Browser` …), and a project's files don't always import one. On a miss, the failing keyword itself says which library is meant.
- **Cost:** about 1.3 s for the import plus the resend. The index is built once per environment, about one libdoc run per library.
- **As implemented:**
  - One Python process documents every candidate with `robot.libdocpkg.LibraryDocumentation`: 2.5 s for Browser, SeleniumLibrary, RequestsLibrary, AppiumLibrary and the standard libraries. The first real miss took 6.5 s in all, including the import and `New Browser`.
  - No `.imports` round trip: a keyword that the index attributes to a library already imported would not have failed with "No keyword".
  - The whole failed send is resent, not just from the failing line on. robotcode's `.save` keeps only passed sends, so lines before the failing one would otherwise be missing from the saved test.
  - `.save` writes the session's `Import Library    Browser` as `Library    Browser` under `*** Settings ***` (checked in a real session), so no save instruction is needed.

**D5. Checks before sending, without rewriting.**
- **Dot-commands:** a REPL line starting with `.` must match a command or alias in robotcode's REPL `.help`, or a unique prefix of a command. robotcode 2.9.0.dev230 resolves these the same way: `.k` is `.kw`, and `.de` is ambiguous. The session commands are clear, cwd, doc, exit (quit), help, imports, kw, save and vars (v), plus about 30 debugger commands with short aliases. There is no `.history`. The table is kept in one constant and tested against `robotcode repl` `.help` output in an integration test.
- **Common mistakes** map to the right command: `.lib`/`.library` → `.doc <lib>` or `Import Library    <lib>`, `.keywords` → `.kw`, `.variables` → `.vars`, `.libraries` → `.imports`.
- **The `#` check:** after a separator (two or more spaces, or a tab), an argument matching `#[\w-]` makes the call fail with a `ToolError`. Comment lines (first non-space character `#`), `css=#…`, `\#…` and arguments inside `${...}` pass.
- **Why refuse rather than rewrite:** silent rewriting would leave the agent unaware, and the same mistake would end up in the saved `.robot` file.

**D6. Aliases go through the existing middleware.**
- Add `rf_repl: {code, input → statement}`, `rf_debug: {statement, code → command}` and `rf_doc: {patterns → pattern}` to `ARGUMENT_ALIASES`. The published schema is unchanged.

**D7. The hints are two rules in `builtin_rules.py`.**
- **`browser-pointer-intercepted`:** the pattern is `intercepts pointer events`. The text names the label, text and `force` alternatives, says `role=` fails the same way, and links the `rf-locators` skill.
- **`browser-explore-timeout`:** the pattern is `TimeoutError: .*Timeout 10000ms exceeded`. It attaches to REPL and debug output only, through the existing output-kind check.

**D8. Guidance edits.**
- Replace `Get Aria Snapshot    css=body` in the three hints, the `rf-locators` SKILL.md row, `references/shadow-dom-iframes.md`, `rf-robotcode/references/repl-authoring.md` and the `rf_repl` description.
- New wording: "the form or section you work in (`id=…`/`css=form`); `css=body` only for a first look at a new page; `rf_repl action="find"` for one element".
- The instructions length test (2,500 characters) keeps applying to the server instructions.

**D9. Harness changes ported from the parity wrapper (`scratchpad/parity/run.py`, `agyload.py`).**
- `agy-` models in `Harness.command`, `.agents/mcp_config.json` in `prepare`, and an agy loader in `graders.load_transcript`. An agy stream starts with `{"event": "init"}`.
- `mcp@<label>` conditions with `--rf-mcp label=dir`. With rf-mcp in the project environment, the server runs there with `<dir>/src` first on `PYTHONPATH`. Under `uv run --directory <dir>` it would run in the checkout's own venv, where robotcode does not see the project's libraries. `mcp+sync@<label>` runs that tree's `sync-skills`.
- `--guard`.
- `ux_tricentis` in the baseline suite.
- The legacy (0.36) condition stays in the scratchpad. It is not part of the product harness.

**D10. Experiments that confirm the assumptions.**
- **E0, deterministic:** before implementation, freeze `spike1.py` as `tests/e2e/agent_eval/spike_snapshots.py` (no agent, real browser, network). Run it on `main` and on the branch, reporting:
  - output characters per statement class;
  - snapshot characters, plus controls kept, which must be 100%;
  - failures prevented: `#make`, `.lib`, `New Browser` without an import;
  - seconds for the styled-radio alternatives.
- **E1, agents:** `ux_tricentis`, `s6_web_author` and `fx_browser` × Haiku, `cx-gpt-6-luna`, `agy-gemini-4-hydrogen-low` × conditions `mcp`/`mcp+sync` (this change) and `mcp@main`/`mcp-sync@main` × 2 repetitions, with `--guard`. That is 36 runs at `--parallel 2`, about 2 hours.
- **Acceptance (E1, branch vs main):**
  - REPL/debug output characters per run −30% or better;
  - inspection characters per run −40% or better;
  - 0 "No keyword with name" failures for keywords that only one installed library provides;
  - failed REPL sends per run −30% or better;
  - pass rate not lower;
  - median turns and median wall time not higher by more than 10%, given the run-to-run noise at 2 repetitions.
- **Reporting:** results go into the change's tasks and the harness README. A miss on a target is reported as such, not tuned away.

## Risks / Trade-offs

- **[Filtering hides something an agent needed]** → Patterns are explicit and seeded from real transcripts, failed parts are never filtered, `output="full"` is one argument away, and E0 checks that controls are kept.
- **[Snapshot reduction hides text needed for an assertion, such as a price]** → Only above 1,500 characters. The note tells how to `find` the text. Scoped snapshots usually stay under the threshold. E1 Tricentis (asserting a price) covers it.
- **[An import-on-miss line ends up in `.save` output as a step]** → Checked: robotcode 2.9.0.dev230 saves it as `Library    Browser` under `*** Settings ***`. An integration test keeps it that way.
- **[Building the libdoc index is slow for many installed libraries]** → Lazy (first miss only), per-environment cache, candidates limited to catalogue-known libraries and the standard libraries, 60 s budget. Past the budget, fall back to the plain failure plus the existing hint.
- **[The dot-command list drifts from robotcode]** → An integration test compares it with `robotcode repl` `.help`, and unknown prefixes keep failing safely.
- **[Agent results are noisy at 2 repetitions]** → The acceptance targets the robust metrics (characters, failure counts). Turns and wall time only need to be no worse. Versions are interleaved within the sweep.
- **[The default output changes for existing users]** → It's additive and documented. `output="full"` gives the old behaviour, and release notes mention it.

## Migration Plan

- **Rollout:** no configuration migration; ships with 2.0.0. `docs/MCP_TOOLS.md` is regenerated, and the release notes describe concise output, `find` and import-on-miss.
- **Rollback:** callers pass `output="full"`. Reverting the change restores the previous behaviour, with no stored state.

## Open Questions

- Should robotcode get an upstream request for a REPL log-level option or a preload option? This is deferrable, since D1 and D4 work without it.
- Does SeleniumLibrary `Get Source` deserve an HTML reducer? Decide after E1, based on Selenium transcripts. E1 had no Selenium scenario, so this is still open.
- **E1 missed the size and time targets** (results in the harness README, 2026-12-14). It met pass rate (10/18 → 15/18) and "No keyword" (7 → 0), and missed output (+30%), inspection (+18%), failed sends (+16%), turns (+66%) and wall time (+64%). Follow-ups, each to be measured with the same E1 before it is kept:
  - **`output="full"` is taken as the safe default.** gpt-6-luna used it from its first send in 4 of 6 runs, and Haiku in 2. Those 167 of 356 sends made 70% of the output; concise sends averaged 612 characters against 1,310 on main.
    - Proposal: stop advertising `full` in the `rf_repl` description, so only the hidden-lines note and the parameter description mention it.
    - Alternatively, apply `full` to snapshots only and keep filtering routine INFO lines.
  - **Multi-tab forms stay large.** Tricentis keeps all four tabs' fields in the DOM, so a reduced `id=insurance-form` snapshot is still 4-5k characters. Options: a lower threshold for repeated snapshots of the same scope, or pointing to `find` more strongly. `find` was never called.
  - **Longer runs are partly longer successes.** gpt-6-luna kept working on Tricentis for 45 and 118 turns where main gave up after 15-17. A turn or time budget hint is out of this change's scope.
  - **More aliases from the agy transcripts:** `rf_repl` `start` with `imports`/`libraries`, and `rf_debug` `action="eval"`.
