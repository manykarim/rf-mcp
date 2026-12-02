# Tasks

## 1. Instructions

- [x] 1.1 In `src/robotmcp/skills/provider.py`:
  - add `_BDD_ROW` (`| Gherkin or Given/When/Then given as input | read skill://rf-bdd/SKILL.md first |`);
  - place it in `_ROUTING` after `{ui_row}`;
  - fill it only when a startup skill summary is named `rf-bdd` (D1, D2).

  Verify: the tests in 2.1.
- [x] 1.2 Replace `_OFFICIAL_COMMANDS` with the compact line of D3, ending "Their robotcode skill is skill://rf-robotcode/SKILL.md.", and `_OFFICIAL_CATALOG` with "Official skills ({count}, robotframework-plugins): list_resources; the ones matching your project's libraries come with your first tool result as project_skills." Verify: the tests in 2.2.
- [x] 1.3 Rework the catalogue layout in `build_server_instructions` (D4):
  - reserve the catalogue heading, the optional project-skills note, the official line, the table header, the `rf-robotcode` row and a final `| more skills | list_resources | <names> |` row;
  - give the custom-hints note only the space left, always naming `rf-mcp doctor`;
  - add rows in catalogue order while the remaining names still fit;
  - name the rest in the final row, cutting names to `...` only when even they do not fit.

  Verify: the tests in 2.3.

## 2. Tests

- [x] 2.1 In `tests/test_skills_provider.py`, test the row:
  - with a fake bundle whose `rf-core` has `rf-bdd` (ten skills), the `rf-bdd` row is present;
  - with `_NINE` (no `rf-bdd`) and without the package, it is absent;
  - with a ref-channel snapshot that adds `rf-bdd` to a bundle without it (`remote.publish` in `tests/conftest.py`), it is present;
  - with a startup-project skill named `rf-bdd` that shadows the official one, it is present.

  Verify: `uv run pytest tests/test_skills_provider.py -q`.
- [x] 2.2 Update `test_instructions_with_official_skills` and `test_instructions_without_official_skills` to the new wording:
  - "Official skills (9, robotframework-plugins): list_resources", and no "library skills";
  - "Their robotcode skill is skill://rf-robotcode/SKILL.md";
  - `repl=rf_repl`.

  Update `_MAPPING` accordingly. Verify: `uv run pytest tests/test_skills_provider.py -q`.
- [x] 2.3 Add layout tests, each asserting at most 2,500 characters plus the heading and the `rf-robotcode` row:
  - server mode in a project with two project skills (descriptions of 110+ characters) and ten official skills including `rf-bdd`: both project skill names appear, as rows or in the `more skills` row;
  - server mode outside a project with `rf-bdd` and three 120-character hint load errors: the note names `rf-mcp doctor`;
  - client mode with the same project and `rf-bdd`;
  - a project with twelve project skills: the final row ends with `...` and the length still holds.

  Verify: `uv run pytest tests/test_skills_provider.py -q`.
- [x] 2.4 In `tests/test_official_package.py`, assert for the installed package that `rf-bdd` is served, the instructions contain the `rf-bdd` row, "Official skills (" and `skill://rf-robotcode/SKILL.md`, and are at most 2,500 characters long. Skip when the installed package has no `rf-bdd`. Verify: `uv run pytest tests/test_official_package.py -q`.

## 3. Dependency

- [x] 3.1 Run `uv lock --upgrade-package robotframework-plugins` and `uv sync --frozen --all-extras --group dev`. Verify:
  - the locked version is 5.1.0 or newer: `uv run python -c "import robotframework_plugins as p; print(p.__version__)"`;
  - `rf-bdd` is in its `skills_dirs()` content;
  - `pyproject.toml` still says `robotframework-plugins>=5.0`.
- [x] 3.2 With the locked package, measure the instructions in three cases: server mode in a project, server mode outside a project, and client mode. Each must be at most 2,500 characters, with the `rf-bdd` row and the `rf-robotcode` row. Record the three lengths in the PR description.

## 4. Evaluation

- [x] 4.1 In `experiments/library-aware-skills-eval/harness.py`:
  - add `--max-tokens`, default 32000, passed to `agent_loop`;
  - retry HTTP 429 with a pause inside `chat`'s own retry loop;
  - retry a reply with neither text nor tool calls up to three times, recording each with its finish reason and adding its tokens and cost to the run.

  In its README, note that the recorded results used an 8,000 cap. Verify: a unit test in `tests/` with a fake `urllib` opener covers a 429 followed by success and an empty reply followed by a tool call, plus `--help` listing `--max-tokens`.
- [x] 4.2 Add `experiments/official-bdd-routing-eval/`:
  - `bdd_eval.py`, which imports the harness, derives the repository from `Path(__file__).resolve().parents[2]` and has no `H.chat` monkey-patch;
  - `LoanDesk.py` and its mutants `LoanDesk_fee.py` and `LoanDesk_limit.py`;
  - `proposed.py` (the text of arms C, D and E, with E as the default row), `report.py`;
  - `smoke.py`, using a temporary folder.

  Include the grader fixes of D7. Commit no `.env` content, transcripts or run folders. Verify:
  - `uv run python experiments/official-bdd-routing-eval/smoke.py` reports analyze, run and both bugs caught, with a score of 1.0;
  - `uv run ruff check experiments` passes.
- [x] 4.3 Write the experiment README:
  - setup;
  - arms A (today), B (today plus the broad row), C (this change with the broad row), D (this change without a row) and E (this change: the narrow row);
  - tasks: Gherkin, plain rules, and a ticket with acceptance criteria;
  - grading, with the score's limits (D7, risks);
  - every result table: the 8k and 32k runs, the confirmation run, the two negative controls and arms C, D and E, all scored with the fixed grader; and the 9 runs that hit the time or turn limit.

  Verify: the numbers match `report.py` over the recorded JSONL files.
- [x] 4.4 After 1.1–1.3, check that arm E of `bdd_eval.py --print-instructions` matches the server's own `instructions` for the same project, character for character, so the recorded arm E results apply to the implementation. If they differ, rerun arm E on the Gherkin and plain tasks (3 models × 3 runs each) and update the README. Verify: the comparison output.

## 5. Docs and checks

- [x] 5.1 Update `README.md`:
  - the server instructions bullet mentions the `rf-bdd` routing row and the `more skills` row;
  - the official-skills paragraph names the general `rf-core` skills, Gherkin/BDD with `rf-bdd` from 5.1.0, next to the library skills.

  Verify: read the diff.
- [x] 5.2 Run `uv run ruff check .`, `uv run mypy src` and `uv run pytest -q`; all must pass. Then run `openspec validate rf-bdd-routing --strict`.

  Done: ruff passes after renaming `l` in `tests/fixtures/ledger` (E741, already on main). pytest passes after removing a leftover
  `.venv/Lib/site-packages/Browser` folder that made three Browser cookbook tests run without the library. `mypy src` still
  reports 47 errors that main 58abb1a has too (fastmcp `ToolAnnotations` and type-alias drift in `server.py`, `session_runner.py`,
  `cli_runner.py`, `hints/`, and the existing import fallback in `provider.py`); none comes from this change, and they are left
  for a change of their own.
