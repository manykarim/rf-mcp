# Tasks

## 1. Pinned-checkout tests replaced by the installed package

- [x] 1.1 Remove `test_builtin_links_resolve`, `OFFICIAL_PLUGINS_DIR`, `OFFICIAL_PLUGINS_COMMIT` and `_official_served` from `tests/test_hint_skill_links.py`, and `test_the_pinned_official_catalogue_names_one_skill_per_library` from `tests/test_skill_catalog.py`; verify `grep -rn RF_MCP_OFFICIAL_PLUGINS_DIR tests src docs README.md` finds nothing outside `openspec/`
- [x] 1.2 Parametrize `test_every_builtin_hint_link_resolves` in `tests/test_official_package.py` per `(rule id, uri)`, and extend `test_the_installed_package_is_served_and_matched` to the five libraries (RequestsLibrary, AppiumLibrary, Browser, SeleniumLibrary, PlatynUI with `supported` per catalogue range); verify both pass and that a deliberately broken URI in a copy of the rules fails with its rule id

## 2. Skip handling and the integration marker

- [x] 2.1 Add `--fail-on-skip` to `tests/conftest.py` (exit status 1 and a list of skipped node ids with reasons) and register the `integration` marker in `pyproject.toml`; add a pytester-free test that runs `pytest` in a subprocess on a temporary test file with one skip and asserts a non-zero exit and the node id in the output with the option, exit 0 without it
- [x] 2.2 Create `tests/web_env.py` with `MISSING_BROWSER_MARKERS` (moved from `test_cookbook.py`), `has_modules()` and `web_python()` (`RF_MCP_WEB_PYTHON`, else `RF_MCP_COOKBOOK_PYTHON`, else None); switch `test_cookbook.py` to it and mark the module `integration`; make `_ledger()` keep the fixture's stderr and include its tail in the "did not come up" error; verify `pytest tests/test_cookbook.py -rs` reports the same 8 skips as before in the dev venv
- [x] 2.3 Mark `test_libdoc_index_on_a_web_environment` and `test_browser_page_source_and_javascript_result_are_saved` `integration`; skip them via `web_python()` and `has_modules()` with a reason naming the library and variable; in the output-files test wait for the `http.server` to answer before the session, `wait()` after `terminate()`, and skip with the markers' reason when the Browser send fails with a missing-browser message; verify with `RF_MCP_WEB_PYTHON` set to `C:/rflab/fx` and `PLAYWRIGHT_BROWSERS_PATH` unset that the test now skips naming `rfbrowser init`, and with it set that it passes

## 3. Setup script and documentation

- [x] 3.1 Write `scripts/setup_test_envs.py`: create `.test-envs/integration` with uv (Python 3.12), install the pinned libraries of design D3 plus `robotcode[all]>=2.9.0`, run `rfbrowser init chromium` with `PLAYWRIGHT_BROWSERS_PATH=.test-envs/ms-playwright` (`--with-deps` passed through), stop with a clear message when Node is missing, and print the four variables for bash and PowerShell (`--github-env` appends them to `$GITHUB_ENV`); add `.test-envs/` to `.gitignore`; verify on this Windows machine that the script completes, `git status` shows no `.test-envs`, and `uv run pytest -m integration --fail-on-skip -rs` passes 10 tests with the printed variables set
- [x] 3.2 Replace README section 3 ("Verified cookbook snippets") with a `##` section "Running the full test suite" after "Project Customization" (OpenTelemetry becomes section 3): the setup script, every opt-in variable (`RF_MCP_COOKBOOK_PYTHON`, `RF_MCP_FIXTURE_PYTHON` with python-multipart, `RF_MCP_WEB_PYTHON`, `PLAYWRIGHT_BROWSERS_PATH`, `RF_MCP_LIVE_FETCH`), `-m integration --fail-on-skip`, and the platform skips that remain (Windows-only checks, Docker on Ubuntu only, symlinks needing Developer Mode); link it from `tests/e2e/agent_eval/README.md`; verify `test_docs_versions.py` still passes and the README names each variable the tests read from the environment (`grep -rhoE '(environ\.get\(|environ\[|getenv\()"RF_MCP_[A-Z_]+"' tests/*.py tests/web_env.py`; the other `RF_MCP_*` names in tests are server settings set by the tests and documented in docs/CONFIGURATION.md)

## 4. CI jobs

- [ ] 4.1 Add job `integration` to `.github/workflows/ci.yml` as in design D6 (ubuntu-latest, Node 22, Playwright cache, setup script with `--with-deps --github-env`, `pytest -m integration --fail-on-skip -rs --junitxml`, upload); verify on the pull request that the job runs 10 tests, 0 skipped, and that job `test` still runs and reports its skips
- [ ] 4.2 Add job `live-skills` to `.github/workflows/e2e-weekly.yml` (`if: github.event_name != 'pull_request'`, no OpenRouter gate, `RF_MCP_LIVE_FETCH=1`, `GITHUB_TOKEN`, `pytest tests/test_official_package.py -k live --fail-on-skip -rs`); verify locally with `RF_MCP_LIVE_FETCH=1 uv run pytest tests/test_official_package.py -k live --fail-on-skip` (2 passed) and, after merge, by one manual dispatch of the workflow

## 5. Integration

- [ ] 5.1 Run the full suite locally without the opt-in variables (only the platform skips and the 10 integration tests skip; ruff and mypy clean), then compare the skip lists of the pull request's `test` jobs with the platform skips listed in README section "Running the full test suite"; verify no other skip remains
- [x] 5.2 Run `openspec validate run-skipped-tests --strict`; verify it is valid

## Workflow follow-up

- Making `integration` a required status check in the repository's branch protection (repository setting, by the maintainer).
- Archive this change after review.
