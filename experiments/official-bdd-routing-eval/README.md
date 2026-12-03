# Official BDD routing: evaluation

robotframework-plugins 5.1.0 adds `rf-bdd`, an `rf-core` skill for writing Robot Framework tests from Gherkin and
Given/When/Then specifications. This evaluation measures whether agents on rf-mcp find and follow that skill, and
whether a routing row in the server instructions helps. It is the evidence for `openspec/changes/rf-bdd-routing`.

A model on OpenRouter works through tool calls against an in-memory rf-mcp server, with the agent loop of
[`../library-aware-skills-eval/harness.py`](../library-aware-skills-eval/harness.py). Only the system prompt, the
server instructions, differs between arms. Each run gets a fresh project with `lib/LoanDesk.py`, a small keyword
library for a library loan desk. The project's `.robotframework/rf-mcp.toml` points at the evaluation interpreter.

## Arms

The instruction texts are in [`proposed.py`](proposed.py). `bdd_eval.py --print-instructions` prints them.

| arm | instructions | `rf-bdd` row |
| --- | --- | --- |
| A | rf-mcp before rf-bdd-routing | none |
| B | A plus a routing row | broad: `Given/When/Then, Gherkin, acceptance criteria` |
| C | rf-bdd-routing (new command line, "Official skills", catalogue layout) | broad |
| D | rf-bdd-routing | none |
| E | rf-bdd-routing as implemented | narrow: `Gherkin or Given/When/Then given as input` |

Arm E is character for character the server's own `instructions` for the evaluation project:
`--print-instructions` marks it "(the server's own instructions)". Arm B is 2,504 characters long, because the row
was added to finished instructions; that is why rf-bdd-routing reworks the catalogue layout.

## Tasks

`--task` picks one of three prompts about the same two rules: at most 3 books on loan, and a late fee of 0.50 EUR per
day after 14 days.

- **bdd**: a Gherkin feature with two rules, two scenarios and a scenario outline, to automate.
- **plain**: the same rules as plain bullets (negative control: nothing asks for BDD).
- **ac**: a ticket with "Acceptance criteria:" that asks for keyword-driven tests (negative control for the words
  "acceptance criteria").

## Grading

Through the same server's tools:

- **pass** means `rf_analyze` is clean, `rf_run` passes, and at least three tests ran.
- **strict** means pass, and the suite also fails against both mutants of the library: `LoanDesk_fee.py` charges
  0.40 EUR per day, and `LoanDesk_limit.py` allows a fourth book. The grader deletes `lib/__pycache__` around each
  swap, so a stale `.pyc` cannot hide a mutant.
- **read_bdd** and **read_lang** mean the agent read `skill://rf-bdd/...` or `skill://rf-language/...`.
- **score** is the share of six checks that hold:
  - every test is made only of Given/When/Then/And/But steps (for a templated test, the template keyword's body);
  - suite `Metadata    Feature`;
  - a `feature:` tag;
  - `rule:` tags;
  - a templated outline;
  - at least 80% of the keywords documented.

**Limits of the score.** Three of the six checks (`Feature` metadata, `feature:` and `rule:` tags) are `rf-bdd`'s
own conventions. So the score measures whether the official guidance is followed, not test quality in general. It
says nothing about the plain and ac tasks beyond "did the agent write BDD-style tests unasked".

**Limits of the evaluation.** One fixture library, three models and three to five runs per cell. The read effect is
large and repeats across arms and tasks; the score differences between C and E are within noise.

## Setup

```bash
# evaluation interpreter (outside the repo): Robot Framework for the run projects
uv venv --python 3.12 <scratch>/evalenv
uv pip install --python <scratch>/evalenv/Scripts/python.exe "robotframework>=7.3" "robotcode[all]==<rf-mcp's robotcode>"
```

rf-mcp itself runs from the repository environment, which locks robotframework-plugins 5.1.0.
`OPENROUTER_API_KEY` (and optionally `OPENROUTER_BASE_URL`) come from the environment or the repository's `.env`;
they are never printed or written to the results.

## Run

```bash
uv run python experiments/official-bdd-routing-eval/smoke.py   # no model: grades a reference suite, score 1.0
uv run python experiments/official-bdd-routing-eval/bdd_eval.py --python <scratch>/evalenv/Scripts/python.exe \
    --models deepseek/deepseek-v4.1-flash-1017 openai/gpt-6-luna minimax/minimax-m3.1-flash \
    --task bdd --arms A E --reps 3 --jobs 2 --workdir <scratch>/bdd-work --out <scratch>/bdd-work/bdd.jsonl
```

The tables below come from `report.py` over the recorded files, the 8,000-token batch on its own:

```bash
cd experiments/official-bdd-routing-eval
uv run python report.py results/bdd-AB.jsonl results/bdd-[CDE].jsonl results/plain-*.jsonl results/ac-*.jsonl
uv run python report.py results/bdd-8k.jsonl
```

Defaults: 50 turns, 1,200 seconds per run, 32,000 completion tokens per reply. Results are appended one JSON line per
run, and a second invocation skips the runs already in the file. Projects and transcripts stay under
`<workdir>/runs/`; they are not committed.

## Results

Recorded on 2026-12-01 with robotframework-plugins 5.1.0. Cost: $3.02 for the 141 recorded runs.
[`results/`](results/) holds one JSONL file per batch. The score fields were recomputed from the saved run folders
with the grader in this folder, after two fixes found in review (the `__pycache__` deletion and the template body
check). That changed four rows of `bdd-AB.jsonl` and moved arm A from 0.47 to 0.45 and arm B from 0.93 to 0.91. The
`__pycache__` fix cannot change a recorded result: a stale `.pyc` could only hide a mutant, and every run that
finished caught both.

### The Gherkin task, 32,000 tokens per reply

`results/bdd-AB.jsonl` (5 runs per model), `bdd-C.jsonl`, `bdd-D.jsonl` and `bdd-E.jsonl` (3 runs per model).

| arm | n | read_bdd | read_lang | strict | score | turns | cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 15 | 3/15 | 3/15 | 15/15 | 0.45 | 29.1 | $0.382 |
| B | 15 | 15/15 | 9/15 | 15/15 | 0.91 | 32.1 | $0.567 |
| C | 9 | 9/9 | 6/9 | 8/9 | 0.96 | 31.1 | $0.335 |
| D | 9 | 3/9 | 3/9 | 6/9 | 0.42 | 24.3 | $0.322 |
| E | 9 | 9/9 | 5/9 | 7/9 | 0.87 | 28.9 | $0.382 |

Per model, reads of `rf-bdd` and score:

| model | A | B | C | D | E |
| --- | --- | --- | --- | --- | --- |
| deepseek-v4.1-flash | 0/5, 0.40 | 5/5, 0.97 | 3/3, 1.00 | 0/3, 0.33 | 3/3, 1.00 |
| gpt-6-luna | 0/5, 0.17 | 5/5, 0.80 | 3/3, 0.89 | 0/3, 0.11 | 3/3, 0.83 |
| minimax-m3.1-flash | 3/5, 0.77 | 5/5, 0.97 | 3/3, 1.00 | 3/3, 1.00 | 3/3, 0.75 |

- With a row (B, C, E), every run reads `rf-bdd`; without one (A, D), only minimax does, which lists the resources on
  its own.
- The new wording alone (D) changes nothing against A.
- `rf-bdd` leads to `rf-language` with no row pointing there: 9 of 15 runs read it in B, 3 of 15 in A.

### The negative controls, 32,000 tokens per reply

`results/plain-AC.jsonl`, `plain-E.jsonl`, `ac-AC.jsonl` and `ac-E.jsonl` (3 runs per model).

| task | arm | n | read_bdd | strict | score | turns | cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | A | 9 | 0/9 | 9/9 | 0.15 | 13.6 | $0.067 |
| plain | C | 9 | 4/9 | 9/9 | 0.43 | 21.1 | $0.141 |
| plain | E | 9 | 1/9 | 9/9 | 0.22 | 16.3 | $0.088 |
| ac | A | 9 | 2/9 | 8/9 | 0.19 | 16.1 | $0.091 |
| ac | C | 9 | 4/9 | 7/9 | 0.12 | 15.3 | $0.159 |
| ac | E | 9 | 2/9 | 9/9 | 0.30 | 20.9 | $0.244 |

- The broad row (C) sent 4 of 9 plain-rule runs to `rf-bdd`. They rewrote the tests in BDD style unasked (score
  0.43 against 0.15), at about twice the cost per run.
- The narrow row (E) stays near the no-row baseline on both controls: 1 of 9 and 2 of 9 reads.
- The ac arm E cost is mostly one model: minimax took 38 turns on average there.

### The Gherkin task, 8,000 tokens per reply

`results/bdd-8k.jsonl`, the first try with the harness's former fixed cap (5 runs per model, arms A and B).

| arm | n | read_bdd | strict | score | cost |
| --- | --- | --- | --- | --- | --- |
| A | 15 | 4/15 | 5/15 | 0.25 | $0.111 |
| B | 15 | 15/15 | 6/15 | 0.93 | $0.131 |

At this cap, reasoning models often spent the whole budget on reasoning and returned an empty reply
(`finish_reason: "length"`), which ended the run before a test was written: 16 of the 30 runs, all ten of
minimax's and six of deepseek's. Three gpt-6-luna runs ended on rate limits (HTTP 429) after the harness's five
attempts. That is why the harness now takes `--max-tokens` (default 32,000), asks again after an empty reply, and
waits out rate limits. The read effect of the row was already the same.

### Runs that hit a limit

17 of the 111 runs at 32,000 tokens hit the 50-turn or 20-minute limit, all of them minimax runs, in every arm.
8 of them had already written a suite that passed strict grading. The other 9 are the only strict failures at
32,000 tokens:

| task | arm | run | limit |
| --- | --- | --- | --- |
| ac | A | r2 | 20 minutes, 17 turns |
| ac | C | r0 | 20 minutes, 21 turns |
| ac | C | r2 | 20 minutes, 13 turns |
| bdd | C | r0 | 20 minutes, 39 turns |
| bdd | D | r0 | 20 minutes, 29 turns |
| bdd | D | r1 | 20 minutes, 25 turns |
| bdd | D | r2 | 50 turns |
| bdd | E | r1 | 20 minutes, 48 turns |
| bdd | E | r2 | 20 minutes, 5 turns (slow API replies; no suite written) |

Every run that finished passed `rf_analyze` and `rf_run` and caught both mutants, in every arm. So the row changes
how the tests are written, not whether they pass.

Empty replies at 32,000 tokens: three in all (two in C, one in D), each asked for again by the evaluation's retry.
In these recorded runs, the retry happened inside the chat call, so the tokens and cost of those three empty replies
are not in the totals; the harness now adds them.
