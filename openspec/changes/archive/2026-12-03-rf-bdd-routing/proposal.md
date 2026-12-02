# Proposal

## Why

robotframework-plugins 5.1.0 (2026-11-23) adds `rf-bdd`, an `rf-core` skill for writing Robot Framework tests from "Given/When/Then specs, step vocabularies, Gherkin or acceptance criteria" (its own description). rf-mcp serves it, but nothing in the server `instructions` names it. The official skills show up only as a count, in a line that calls them "library skills".

An evaluation tested this with three small models on OpenRouter (deepseek-v4.1-flash, gpt-6-luna, minimax-m3.1-flash). They worked on a fixture library with two injected bugs, and each run got one of five instruction texts:

- **A:** today's instructions;
- **B:** today's plus a routing row to `rf-bdd`;
- **C:** this change with a broad row ("Given/When/Then, Gherkin, acceptance criteria");
- **D:** this change without any row;
- **E:** this change as proposed, with a narrow row ("Gherkin or Given/When/Then given as input").

There were three tasks:

| task | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| Gherkin feature to automate: read `rf-bdd` | 3/15 | 15/15 | 9/9 | 3/9 | **9/9** |
| Gherkin: follows `rf-bdd`'s conventions (score 0-1) | 0.45 | 0.91 | 0.96 | 0.42 | **0.87** |
| the same rules as plain bullets: read `rf-bdd` | 0/9 | | 4/9 | | **1/9** |
| a ticket with "Acceptance criteria:" that asks for keyword-driven tests: read `rf-bdd` | 2/9 | | 4/9 | | **2/9** |

- **Correctness.** Every run that finished in time passed `rf_analyze` and `rf_run` and caught both bugs, in every arm. The 9 runs that did not finish were all minimax runs that hit the 20-minute or 50-turn limit, in all arms.
- **What the row changes.** It is how the tests are written, not whether they pass.
- **The rename alone does nothing.** Arm D shows that "Official skills" without a row doesn't lead deepseek or gpt-6-luna to the skill; only minimax finds it unprompted, in arms A and D alike.
- **The broad row over-triggers.** It sent 4 of 9 plain-rule runs to `rf-bdd`, and they rewrote the tests in BDD style unasked, at twice the cost. The narrow row keeps every Gherkin run and leaves the other two tasks near the no-row baseline.

The score has six checks:
- tests made only of Given/When/Then steps, an outline's template included;
- `Feature` metadata;
- a `feature:` tag;
- `rule:` tags;
- a templated outline;
- step keywords documented.

Three of them are `rf-bdd`'s own conventions. So the score measures whether the official guidance is followed, not test quality in general.

Two smaller gaps came up on the way:

- `rf-bdd`, `rf-requests` and `rf-restinstance` send the reader to "the `robotcode` skill of the robotcode plugin" for running and debugging. rf-mcp does not serve that skill; its counterpart here is `rf-robotcode`.
- Four of the ten official skills are general `rf-core` skills that fit any project (`rf-bdd`, `rf-language`, `rf-python-library`, `rf-setup`), not library skills.

Measuring the new row also showed that the instructions are out of room:

- **The `rf-robotcode` row can already disappear.** The spec says it always fits, but when custom hints fail to load it is cut today (2,496 characters without it, started outside a project).
- **The new row would squeeze out project skills.** With it, no project or `--skills-dir` skill row fits in server mode. The catalogue drops rows that do not fit without naming them.

## What Changes

- **Routing row for `rf-bdd`.** When a skill named `rf-bdd` is among the skills found at startup, the routing table gets `| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |` after the UI row, like the existing `rf-locators` row. Otherwise the row is left out.
- **Command line for official skills.** It becomes shorter, and it names the `robotcode` skill by its URI: "Official skills show robotcode commands; run them through rf-mcp: repl=rf_repl, robot=rf_run, discover=rf_discover, analyze=rf_analyze, results=rf_results, doc/libdoc=rf_doc, debug=rf_debug. Their robotcode skill is skill://rf-robotcode/SKILL.md."
- **Catalogue line.** It reads "Official skills (N, robotframework-plugins)" instead of "Official library skills".
- **Catalogue that keeps every name.** The catalogue always holds its header, the official skills line and the `rf-robotcode` row. Other rows follow in order: project skills, `--skills-dir` skills, then built-in skills. A row that does not fit is not dropped; its name goes into one last row, `| more skills | list_resources | team-conventions, test-data, rf-locators |`. The custom-hints note gets the space left after that and always points to `rf-mcp doctor`. The instructions stay at most 2,500 characters.
- **Dependency.** `uv.lock` moves to robotframework-plugins 5.1.0. The `robotframework-plugins>=5.0` requirement stays: with 5.0 the row is simply absent.
- **Evaluation.**
  - The harness in `experiments/library-aware-skills-eval` gets a `--max-tokens` option, default 32,000, plus retries for HTTP 429 and empty replies. Its recorded results used an 8,000-token cap; reasoning models spent all of it on reasoning and returned empty replies (16 of 30 runs in this evaluation's first try).
  - The evaluation above is added as `experiments/official-bdd-routing-eval/`.

Not in this change:

- Running Robocop from rf-mcp. `rf-bdd` and `rf-language` validate with `robocop check`, which `rf_analyze` does not cover. This is a separate change.
- Routing rows for the other `rf-core` skills. `rf-bdd` sends readers to `rf-language` itself, and there is no evaluation for the others.
- Updating the instructions when the client's workspace folders arrive. The instructions are built once, at startup. A project skill named `rf-bdd` that only the client's workspace folders reveal does not add the row (see design D1).

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- **`mcp-skills-provider`:**
  - "Server instructions as an intent routing table" gets the `rf-bdd` row scenarios.
  - "Instructions translate official skill commands to rf-mcp tools" adds the `robotcode` skill.
  - "Official skills take one line in the instructions catalogue" changes in three ways: the official skills are not called library skills, the catalogue keeps the names of rows that do not fit, and the `rf-robotcode` row and the catalogue head are reserved ahead of the custom-hints note.

## Impact

- **Code:** `src/robotmcp/skills/provider.py`: `_ROUTING`, a new `_BDD_ROW`, `_OFFICIAL_COMMANDS`, `_OFFICIAL_CATALOG`, and the catalogue and hint-note layout in `build_server_instructions`.
- **Tests:**
  - `tests/test_skills_provider.py`:
    - with and without `rf-bdd`;
    - a ref-channel snapshot;
    - a project skill shadowing `rf-bdd`;
    - project skills next to ten official skills;
    - hint load errors;
    - the started-outside-a-project case.
  - `tests/test_official_package.py` checks the real package.
  - A harness test covers the retries.
- **Dependencies:** `uv.lock` (robotframework-plugins 5.0.0 to 5.1.0). `pyproject.toml` is unchanged.
- **Docs:** `README.md`, the server instructions bullet and the official-skills paragraph.
- **Experiments:** `experiments/library-aware-skills-eval/` (harness and README) and the new `experiments/official-bdd-routing-eval/`.
- **Agents:**
  - Clients see one more routing row when `rf-bdd` is served.
  - In server mode, catalogue rows other than `rf-robotcode` more often shrink to names in the `more skills` row.
  - No tool, argument or result changes.
