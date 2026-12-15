# Proposal

## Why

36 tests are skipped on every machine and in every CI job, because each needs something the default setup lacks. The skipped tests are:
- the cookbook snippets (Browser, SeleniumLibrary, RequestsLibrary);
- the two Browser REPL tests;
- the hint-link and catalogue checks against a checkout of the official skills at commit 37562367 (2026-11-12);
- the live skills fetch from GitHub.

So CI has never run any of them. The `mcp-skills-provider` spec says that a cookbook snippet that stops working fails the build, and today it doesn't. A local run on 2026-12-15 with the environments set passed 35 of the 36. The exception is the symlink test, which needs Windows Developer Mode. That run also showed four problems:
- The output-files Browser test fails instead of skipping when the Playwright browser is missing.
- `PLAYWRIGHT_BROWSERS_PATH` is needed and not documented.
- The local web environment's robotcode was below 2.9.0, so the run passed only through uv layering.
- The pinned checkout tests check the same links as `test_every_builtin_hint_link_resolves`, which already runs against the installed `robotframework-plugins` 5.1.0. That installed package is what users get.

## What Changes

- **Remove the pinned-checkout tests.** `test_builtin_links_resolve` (22 tests) and `test_the_pinned_official_catalogue_names_one_skill_per_library` go away, together with `RF_MCP_OFFICIAL_PLUGINS_DIR`. The installed-package test then matches all five catalogue libraries:
  - RequestsLibrary, AppiumLibrary, Browser, SeleniumLibrary and PlatynUI;
  - today it covers only Browser and RequestsLibrary.
- **New CI job `integration`** on ubuntu-latest:
  - It builds one test environment outside the dev venv with the web and API libraries, robotcode 2.9.0 or newer and a Playwright Chromium.
  - It runs the tests marked `integration`: 8 cookbook tests and 2 Browser REPL tests.
  - It fails when any of them is skipped.
- **A `--fail-on-skip` pytest option** in `tests/conftest.py`: a run that skipped any test exits non-zero and lists the skipped tests.
- **Weekly live-fetch job** in `e2e-weekly.yml`, separate from the OpenRouter agent eval:
  - it runs `tests/test_official_package.py` with `RF_MCP_LIVE_FETCH=1` and `GITHUB_TOKEN`, with `--fail-on-skip`;
  - it runs on schedule and on manual dispatch, not on pull requests.
- **One setup script** (`scripts/setup_test_envs.py`):
  - CI and developers both use it to create `.test-envs/integration`;
  - it prints the variables to set;
  - `.test-envs/` is added to `.gitignore`.
- **Test fixes:**
  - The output-files Browser test skips on the same missing-browser messages as the cookbook. Those messages move to one shared helper.
  - The test waits for its local web server to answer and waits for it to stop.
  - The two Browser REPL tests skip when the configured Python lacks the library.
  - `RF_MCP_WEB_PYTHON` falls back to `RF_MCP_COOKBOOK_PYTHON`.
  - The ledger fixture shows its error output when it fails to start.
- **Docs:** one "Running the full test suite" section lists every opt-in variable, including `PLAYWRIGHT_BROWSERS_PATH` and the missing `python-multipart`. It is linked from the agent eval README.

Not in this change:
- Making `integration` a required check, which is a repository setting.
- Raising `robotframework-plugins` to `>=5.1`.
- The platform-dependent skips: Windows-only checks on Linux and macOS, Docker only on Ubuntu, symlinks on Windows without Developer Mode.

## Capabilities

### New Capabilities

- `ci-test-execution`: which tests CI runs and where, the integration job and its test environment, failing on unexpected skips, the weekly live-fetch job, and the shared local setup.

### Modified Capabilities

- `mcp-skills-provider`: the cookbook snippets are verified in the CI integration job, where a skipped snippet fails the build. Outside that job a missing library or browser skips with the setup it needs.
- `robotcode-error-hinting`: built-in hint links are checked against the installed (locked) official skills package, not a pinned checkout.

## Impact

- **CI:** `.github/workflows/ci.yml` gets the new `integration` job; `.github/workflows/e2e-weekly.yml` gets the new live-fetch job.
- **Tests:**
  - `tests/conftest.py`: the `--fail-on-skip` option and the `integration` marker;
  - `tests/test_cookbook.py`: the marker and the ledger error output;
  - `tests/test_output_files.py` and `tests/test_import_on_miss.py`: marker, library check, browser skip, server wait, fallback variable;
  - `tests/test_hint_skill_links.py` and `tests/test_skill_catalog.py`: pinned tests removed;
  - `tests/test_official_package.py`: five-library match.
- **Shared helper:** a new `tests/web_env.py` with the missing-browser markers and the web-Python lookup.
- **Scripts:** a new `scripts/setup_test_envs.py`.
- **Configuration:** `.gitignore` and the `pyproject.toml` pytest markers.
- **Docs:** `README.md` (section 3, "Verified cookbook snippets", becomes the section "Running the full test suite") and `tests/e2e/agent_eval/README.md` (link).
- **CI cost:** one more Linux job per push, about 5 to 8 minutes, most of it setting up the environment and Chromium.
- **Product code:** no change to rf-mcp's behaviour.
