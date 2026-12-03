# Design

## Context

- **How the instructions are built.** `build_server_instructions` in `src/robotmcp/skills/provider.py` runs once at startup (`server.py`, before any client connects). It works on the skill summaries of `resolve_skill_roots(config)`: the startup project's skills, `--skills-dir`, the official skills of the configured channel, and the built-in skills.
  - It fills `_ROUTING` (routing table, authoring loop, rules). The `rf-locators` row (`_UI_ROW`) appears only when a skill of that name is found.
  - It appends the custom-hints note, then `_OFFICIAL_COMMANDS` when official skills are served.
  - The catalogue comes last: the optional project-skills note, the `_OFFICIAL_CATALOG` line, then one row per non-official skill with `rf-robotcode` first. Catalogue lines stop at 2,460 characters, and `| ... | list_resources | more skills |` ends the list. The text before the catalogue is never cut.
- **Lengths today** with robotframework-plugins 5.1.0, measured with the real server:

  | startup case | length | catalogue rows |
  | --- | --- | --- |
  | server mode, project with two project skills | 2,466 | rf-robotcode, team-conventions, `...` |
  | server mode outside a project | 2,368 | rf-robotcode, `...` |
  | server mode outside a project, custom hints failed to load | 2,496 | `...` only: **no `rf-robotcode` row** |
  | client mode, project with two project skills | 2,364 | rf-robotcode, team-conventions, test-data, `...` |

  The built-in `rf-requests` row is absent because the official `rf-requests` shadows it. Rows past the cut are dropped without naming them.
- **Where official skills come from.** `load_official_skills(channel)` serves the installed package or a fetched snapshot of a ref. Which skills exist depends on that channel, not on the installed package version.

## Goals / Non-Goals

**Goals:**
- Agents given Gherkin or Given/When/Then text to automate read `rf-bdd` before writing tests, whenever the skill is found at startup, without sending tasks that don't ask for BDD there.
- Every skill the server finds at startup stays named in the instructions, and the `rf-robotcode` row and catalogue head always fit, in every startup case and with any custom-hint errors.

**Non-Goals:**
- Routing rows for the other `rf-core` skills (D5).
- Running Robocop.
- Changes to `project_skills` pointers. `rf-bdd` is not tied to a library, so the library inventory can never match it.
- Rebuilding the instructions when the client's workspace folders arrive (D1).

## Decisions

### D1. Key the row on a startup skill named `rf-bdd`

The row is added when the startup skill summaries contain `rf-bdd`, the same test `_UI_ROW` uses for `rf-locators`. This covers:
- the bundled 5.1.0 content;
- a ref-channel snapshot that has the skill, and leaves the row out for one that lacks it;
- `--skills-dir`;
- a startup-project skill named `rf-bdd` that shadows the official one.

In each case the row points to whatever `skill://rf-bdd/SKILL.md` serves.

**Known gap:**
- MCP gives the server its instructions once, at `initialize`. Workspace folders arrive later, through the client's roots.
- So under a global install started outside a project, a project skill named `rf-bdd` that only those folders reveal is served but adds no row.
- This matches how every other startup-dependent part of the instructions behaves. The skill still appears in `list_resources`.

**Alternative:** compare the robotframework-plugins version. Rejected, because a ref channel can serve a snapshot whose skills differ from the installed version's.

### D2. Row wording: Gherkin or Given/When/Then given as input

The row is `| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |`. It uses the same "read ... first" form as the UI row.

The first draft used `rf-bdd`'s own trigger terms: "Given/When/Then, Gherkin, acceptance criteria". The review expected that to over-trigger, so the evaluation ran two negative controls with both wordings. It also ran a baseline with the rest of this change and no row. Reads of `rf-bdd` per task (3 models × 3 runs, Gherkin arms A and B 15 runs):

| task | no row (A) | no row, new wording (D) | broad row (C) | narrow row (E) |
| --- | --- | --- | --- | --- |
| Gherkin feature | 3/15 | 3/9 | 9/9 | 9/9 |
| the same rules as plain bullets | 0/9 | | 4/9 | 1/9 |
| ticket with "Acceptance criteria:", keyword-driven tests asked | 2/9 | | 4/9 | 2/9 |

- **The broad row over-triggers.** It sent 4 of 9 plain-bullet runs to the skill, with no trigger word in the task. Those runs rewrote the tests in BDD style without being asked (score 0.43 against 0.15), at twice the cost per run ($0.016 against $0.007).
- **The narrow row keeps what matters.** It still reaches every Gherkin run, while the other two tasks stay near the no-row baseline.
- **Acceptance criteria stay reachable.** A user who wants BDD from acceptance criteria can ask for Given/When/Then, which the narrow row covers, and `rf-bdd` stays in `list_resources`.
- **The rename alone does nothing.** Arm D shows that "Official skills" without a row does not lead deepseek or gpt-6-luna to the skill; only minimax, which explores `list_resources` on its own, found it in arms A and D.

### D3. A compact command line with the skill URI

"Official skills show robotcode commands; run them through rf-mcp: repl=rf_repl, robot=rf_run, discover=rf_discover, analyze=rf_analyze, results=rf_results, doc/libdoc=rf_doc, debug=rf_debug. Their robotcode skill is skill://rf-robotcode/SKILL.md."

- **Length.** At 246 characters, it is only 7 longer than today's line, although it adds the URI, and 31 shorter than appending a mapping sentence to today's line. The `robotcode ` prefix of each pair and the repeated package name go.
- **Every pair stays explicit.** No `rf_<cmd>` pattern for small models to expand.
- **The `skill://` URI** keeps `rf-robotcode` from being read as a tool name (`rf_*`). It covers the four places where the official skills send readers to "the `robotcode` skill of the robotcode plugin": two in `rf-bdd`, one each in `rf-requests` and `rf-restinstance`.

### D4. A catalogue that reserves its head and never drops a name

`build_server_instructions` lays out the end of the text like this:

1. **Mandatory part:** the catalogue heading, the optional project-skills note, the official line, the table header, the `rf-robotcode` row, and a final row naming every other skill.
2. **Custom-hints note.** It gets what is left of 2,500 characters after the text before the catalogue and the mandatory part. It always names `rf-mcp doctor`, which lists the failed rules. When the space is short, the list of errors is cut. When even that does not fit, the note becomes "Custom hints not loaded; see rf-mcp doctor."
3. **Rows.** They are taken in catalogue order (`rf-robotcode`, project skills, `--skills-dir` skills, built-in skills) while each still leaves room for a final row naming the rest.
4. **The rest:** `| more skills | list_resources | <name>, <name>, ... |`. If even the names do not fit, the last ones become `...`.

Measured with the implemented layout on the real server and 5.1.0, with the narrow row:

| startup case | length | catalogue |
| --- | --- | --- |
| server mode, project with two project skills | 2,415 | rf-robotcode; more: team-conventions, test-data, rf-locators |
| the same, custom hints failed | 2,460 | the same; the short note pointing to doctor |
| server mode outside a project | 2,458 | rf-robotcode; more: rf-locators |
| the same, custom hints failed | 2,495 | rf-robotcode; more: `...` |
| client mode, project with two project skills | 2,454 | rf-robotcode, team-conventions, test-data; more: rf-locators |

A stress run covered 0, 1, 3 and 12 project skills (150-character descriptions), 0 to 40 hint errors, and server mode in and outside a project as well as client mode. All 48 cases were at most 2,500 characters and kept the heading and the `rf-robotcode` row. With up to three project skills, every project skill was named.

Alternatives considered:

- **Shorter descriptions** (75 instead of 110). This frees about 35 characters per row but makes every row less useful, and still drops names once the space runs out.
- **Dropping the URI column.** The URI follows from the name, but tests and agents rely on the literal `skill://` URI in rows. That is a larger change than this one needs.
- **Raising the 2,500 limit.** Three spec requirements set it, from a measured small-model budget. Not this change's call.

### D5. Name only `rf-bdd`

In the evaluation, `rf-bdd` led agents to `rf-language` with no row pointing there: 9 of 15 runs read `rf-language` with the row, against 3 of 15 without. The other general skills (`rf-setup`, `rf-python-library`) map to tasks rf-mcp has not evaluated. They stay reachable through the official skills line and `list_resources`.

### D6. Lock, not floor

`uv.lock` moves with `uv lock --upgrade-package robotframework-plugins` (5.1.0 at the time of writing), so CI tests the content users get. `pyproject.toml` keeps `>=5.0`, because 5.1.0 changes nothing in the bundle API: `CATALOG_FORMAT` is still 1, and `skills_dirs()` and `catalog()` are unchanged. With 5.0 the row is absent (D1). The full suite passed on 5.1.0 during exploration (401 passed).

### D7. The evaluation as a committed experiment

`experiments/official-bdd-routing-eval/` holds:
- the task, the `LoanDesk` fixture library and its two mutants (a wrong late fee, an off-by-one loan limit);
- the grader, the report, and a smoke test that grades a reference suite;
- a README with the arms, tasks, grading and results.

It imports the harness from `experiments/library-aware-skills-eval` and finds the repository from its own path.

Changes to the harness:
- **`--max-tokens`, default 32,000.** The fixed 8,000 is why reasoning models returned empty replies with `finish_reason: "length"`.
- **429 retries.** `chat` retries HTTP 429 with a pause, inside its own retry loop.
- **Empty replies.** A reply with neither text nor tool calls is retried up to three times. Every retry is counted in the run record with its finish reason, and its tokens and cost are added to the run's.

Grading fixes found in review:
- the mutant swap deletes `lib/__pycache__`, so a stale `.pyc` with the same size and second cannot hide a mutant;
- a templated outline counts as steps-only only when the template keyword's own body is Given/When/Then steps.

Re-scoring the 32k runs with the fixed grader moved the scores from 0.47 to 0.45 (instructions today) and from 0.93 to 0.91 (with the row). All results in the proposal and README use the fixed grader.

## Risks / Trade-offs

- **[The row costs turns and money]** → On the Gherkin task, about 3 more turns and $0.013 per run against no row. On the plain-bullet control, the narrow row cost $0.010 per run against $0.007 (one run read the skill). The skill says itself when it does not apply ("Not this skill: ... keyword-driven or data-driven tests without a specification").
- **[The evidence is one fixture library, three models, a few runs per arm]** → The read effect is large and repeated across five arms and three tasks. Correctness was equal in all arms: the 9 failed runs of 111 were all minimax runs that hit the 20-minute or 50-turn limit, in every arm. So the change is about following the official guidance, not about pass rates. The README states these limits.
- **[The score rewards `rf-bdd`'s own conventions]** → It measures whether the official guidance is followed, which is what the row is for. The proposal and README say so.
- **[Server-mode catalogues show fewer descriptions]** → Project skill rows more often shrink to a name in the `more skills` row. The name is enough to `read_resource` it, and today such rows are dropped without a name.
- **[A later robotframework-plugins renames or drops `rf-bdd`]** → The row disappears with the skill (D1). The test fixture keeps the name pinned.

## Migration Plan

No migration. The instructions change at the next start. Rollback is a revert.
