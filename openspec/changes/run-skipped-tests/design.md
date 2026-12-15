# Design

## Context

- **CI today:** job `test` runs `pytest -q -rs` on ubuntu, macOS and Windows with Python 3.11 and 3.12 after `uv sync --group dev`. Commit 785fdf3 skipped 36 tests on Windows, 38 on Ubuntu and 39 on macOS. The extra skips on Ubuntu and macOS are platform checks: cmd.exe, cp1252 and drive letters, plus Docker on macOS.
- **The opt-in tests and what they read:**
  - `test_cookbook.py`: `RF_MCP_COOKBOOK_PYTHON` and `RF_MCP_FIXTURE_PYTHON`, both defaulting to the pytest interpreter. It skips when a module is missing, and also when a run fails with one of `MISSING_BROWSER_MARKERS`.
  - `test_import_on_miss.py::test_libdoc_index_on_a_web_environment` and `test_output_files.py::test_browser_page_source_and_javascript_result_are_saved`: `RF_MCP_WEB_PYTHON`. They skip only when it is unset, and fail when it points at an incomplete environment.
- **Local run on 2026-12-15:** with `C:\rflab\fx` (Browser 21 with BrowserBatteries, SeleniumLibrary 6.9, Requests 0.9.7, robotcode 2.9.0.dev124) the tests passed only after setting `PLAYWRIGHT_BROWSERS_PATH`. The output-files test passed because uv layered robotcode 2.9.0 onto that environment.
- **`e2e-weekly.yml` already installs Browser on Ubuntu:** `actions/setup-node@v4` with Node 22, then `rfbrowser init --with-deps chromium`. The rest of that workflow is gated on `OPENROUTER_API_KEY`.
- **Live fetch:** `robotframework-plugins` 5.1.0 fetches through `api.github.com` and `codeload.github.com`. It sends `ROBOTFRAMEWORK_PLUGINS_TOKEN`, else `GITHUB_TOKEN`, to github.com.
- **Installed package covers the pinned tests:** `test_official_package.py::test_every_builtin_hint_link_resolves` checks the same links as the pinned-checkout test, against the installed package. Matching the installed 5.1.0 catalogue gives RequestsLibrary → `rf-requests`, AppiumLibrary → `rf-appium`, Browser → `rf-browser`, SeleniumLibrary → `rf-selenium`, and PlatynUI → `rf-platynui`. PlatynUI is unsupported at version 0.1.

## Goals / Non-Goals

**Goals:**
- Each test that skips today either runs in some CI job or is removed. The only exceptions are the platform skips.
- A broken integration setup turns the job red instead of skipping silently.
- Local and CI setup come from the same script.

**Non-Goals:**
- Running the integration tests on Windows or macOS. The REPL and session behaviour that differs per platform is already covered by the e2e tests in job `test`.
- Making the container test immune to Docker Hub or PyPI outages on Ubuntu.
- Changing the timeouts in the cookbook `.robot` suites unless the integration job shows they are too tight.

## Decisions

**D1 - Remove the pinned-checkout tests instead of checking out the official repository in CI.**
- The links and catalogue that users get come from the locked `robotframework-plugins` package, and the installed-package tests already run in every `test` job.
- Coverage that moves over:
  - `test_the_installed_package_is_served_and_matched` matches all five libraries;
  - `test_every_builtin_hint_link_resolves` is parametrized per `(rule, uri)`, so a broken link names itself like the removed test did.
- `skills_dir_entries()` reading real `catalog.yaml` files stays covered by the unit tests in `test_skill_catalog.py` with generated catalogues.
- Alternative: `actions/checkout` of MarketSquare/robotframework-plugins at 37562367 in all six `test` jobs. Rejected: it adds a download from another repository to every job, and it tests a commit that users don't get.

**D2 - One separate environment for the integration tests: `.test-envs/integration`.**
- It holds robotframework, `robotcode[all]>=2.9.0`, robotframework-browser, robotframework-requests, robotframework-seleniumlibrary, fastapi, uvicorn, python-multipart and strawberry-graphql.
- All three variables point at it: `RF_MCP_COOKBOOK_PYTHON`, `RF_MCP_FIXTURE_PYTHON` and `RF_MCP_WEB_PYTHON`.
- With robotcode 2.9.0 installed, the REPL tests run that environment's own robotcode, with no uv layering.
- Alternative: install the libraries into the dev venv. Rejected because:
  - `EnvironmentResolver.installed_distributions()` would see Browser in rf-mcp's own environment;
  - libdoc tests would document extra libraries;
  - `test_environment_integration.py` expects RequestsLibrary to be absent;
  - the dev venv would no longer match `uv.lock`.
- Alternative: two environments, one for web and one for the fixture. Rejected: nothing conflicts, and one environment is simpler to set up and cache.

**D3 - `scripts/setup_test_envs.py` builds the environment with uv, and plain Browser with Node, not BrowserBatteries.**
- Steps:
  1. `uv venv .test-envs/integration --python 3.12`;
  2. `uv pip install --python <env python> ...`;
  3. `<env>/rfbrowser init chromium`, with `PLAYWRIGHT_BROWSERS_PATH=.test-envs/ms-playwright`, so browsers live next to the environment on every OS;
  4. print the four variables as shell lines (`export` for bash, `$env:` for PowerShell).
- The library versions are pinned exactly in the script, starting from the versions that pass locally (Browser 21.0.0, SeleniumLibrary 6.9.0, Requests 0.9.7). A Browser update is then a deliberate edit, and it invalidates the browser cache.
- `--with-deps` is passed through for Linux CI.
- The script exits non-zero with a message when Node is missing.
- Alternative: BrowserBatteries, which bundles Node. Not chosen because:
  - the e2e-weekly workflow already proves the Node 22 + `rfbrowser init --with-deps` path on Ubuntu;
  - the BrowserBatteries install command was not verified in this change.

**D4 - Marker `integration` plus `--fail-on-skip`.**
- The 8 cookbook tests (marked per module) and the 2 Browser REPL tests carry `@pytest.mark.integration`. The marker is registered in `pyproject.toml`.
- `tests/conftest.py` adds `--fail-on-skip`. In `pytest_sessionfinish` it reads the terminal reporter's `skipped` reports, and if there are any, prints each node id with its reason and sets the exit status to 1.
- Job `test` keeps running the whole suite without the option, so the integration tests still skip there with their reasons.
- The integration job runs `pytest -m integration --fail-on-skip -rs`.
- Alternative: check the JUnit XML for `skipped == 0` in a workflow step. Rejected: it works only in CI, while the option also works locally.
- Alternative: an environment variable read per test. Rejected: it scatters the check across tests.

**D5 - A shared helper for web-environment checks (`tests/web_env.py`).**
- It holds `MISSING_BROWSER_MARKERS`, which moves from `test_cookbook.py`.
- It provides `web_python()`, which returns `RF_MCP_WEB_PYTHON`, else `RF_MCP_COOKBOOK_PYTHON`, else None.
- It provides `has_modules(python, *modules)`.
- The two Browser REPL tests:
  - skip when `web_python()` is None or lacks the library;
  - wait for the local `http.server` to answer before `New Page`, and `wait()` after `terminate()`;
  - skip with the markers' reason when `New Browser` or `New Page` fails with a missing-browser message.
- Alternative: fail loudly on a missing browser, since `RF_MCP_WEB_PYTHON` is an explicit opt-in. Rejected, because the integration job's `--fail-on-skip` already makes that case loud, and locally a skip with its reason is enough.

**D6 - CI jobs.**
- **`ci.yml` job `integration` (ubuntu-latest, `timeout-minutes: 20`):**
  1. checkout, setup-uv, Python 3.12, `uv sync --group dev`;
  2. `actions/setup-node@v4` with Node 22;
  3. `actions/cache` for `.test-envs/ms-playwright`, keyed on the OS and the hash of `scripts/setup_test_envs.py`. The script pins the Browser version, so a new version changes the hash;
  4. `uv run python scripts/setup_test_envs.py --with-deps`, writing its variables to `$GITHUB_ENV`;
  5. `uv run pytest -m integration --fail-on-skip -rs --junitxml=results/integration.xml`;
  6. upload the results.
- **`e2e-weekly.yml` job `live-skills`:**
  - `if: github.event_name != 'pull_request'`, ubuntu-latest, no OpenRouter gate;
  - `uv sync --group dev`;
  - run `pytest tests/test_official_package.py -k live --fail-on-skip -rs` with `RF_MCP_LIVE_FETCH=1` and `GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}`.

## Risks / Trade-offs

- [The runner's Chrome and chromedriver drift apart] → Selenium fails with "session not created" or "Unable to obtain driver"; the second is a missing-browser marker, and `--fail-on-skip` turns it red. Fix by letting Selenium Manager resolve the driver: remove `CHROMEWEBDRIVER` from PATH in the job.
- [The 4 s timeouts in the cookbook suites are tight on a busy runner] → watch the first runs; raise the suite timeout only if a run fails for that reason (non-goal otherwise).
- [The Playwright download slows every pull request] → the cache in D6; without a cache hit the job is about 3 minutes longer.
- [Upstream `main` of robotframework-plugins breaks the weekly live fetch] → the weekly job goes red without blocking pull requests, which is the intent.
- [A future test adds a skip to an `integration` test for a platform reason] → it would fail the integration job; such tests must not carry the marker.

## Migration Plan

1. Land the test fixes, the helper, the marker and `--fail-on-skip`. Job `test` is unchanged apart from the 23 removed tests and the five-library match.
2. Add the setup script and run it locally on Windows. All 10 integration tests must pass with `--fail-on-skip`.
3. Add the `integration` job and the weekly `live-skills` job, then check the first pull request run and one manual dispatch of the weekly workflow.
4. Rollback: delete the two jobs. The tests keep skipping as before.
