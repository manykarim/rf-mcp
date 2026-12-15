# Spec Delta

## Purpose

Governs which of rf-mcp's tests CI runs and where, so that tests which need libraries, browsers or network access beyond the dev environment run somewhere instead of being skipped everywhere, and a broken setup is not mistaken for a passing one.

## ADDED Requirements

### Requirement: Integration tests run in a dedicated CI job
CI SHALL run every test marked `integration` on each push to `main` and each pull request, in one Linux job with an environment that holds the web and API libraries those tests need. That environment SHALL be separate from the dev environment the other test jobs use.

#### Scenario: Pull request runs the integration tests
- **WHEN** a pull request is opened or updated
- **THEN** the integration job runs the cookbook tests and the Browser REPL tests against a Chromium installed for that job, and reports them in the job's test results

#### Scenario: The dev environment stays without the extra libraries
- **WHEN** the integration job has installed Browser, SeleniumLibrary and RequestsLibrary
- **THEN** the unit test jobs still run in an environment where none of them is installed, so tests that expect them to be absent keep their meaning

### Requirement: An unexpected skip fails the job
The test run SHALL accept an option under which any skipped test makes the run fail and lists each skipped test with its reason. The integration job and the weekly live-fetch job SHALL use it.

#### Scenario: Missing browser in the integration job
- **WHEN** the integration job runs and a cookbook test skips because the Playwright browser is not installed
- **THEN** the job fails and its log names that test and the skip reason

#### Scenario: Default run keeps skips
- **WHEN** a developer runs the tests without the option and a test skips for a missing library
- **THEN** the run passes and the skip is reported with the setup it needs

### Requirement: Live skills fetch runs weekly
The tests that fetch the official skills from GitHub SHALL run on a weekly schedule and on manual dispatch, authenticated with the workflow's GitHub token, and SHALL NOT run on pull requests. This job SHALL NOT depend on the OpenRouter key of the agent evaluation.

#### Scenario: Weekly run without an OpenRouter key
- **WHEN** the weekly workflow runs in a repository without an `OPENROUTER_API_KEY` secret
- **THEN** the live-fetch tests still run, fetch `stable` and `main`, and fail the job if they are skipped or fail

#### Scenario: Pull request does not fetch
- **WHEN** a pull request runs CI
- **THEN** no test fetches from GitHub

### Requirement: One setup creates the integration environment
A single script SHALL create the integration test environment, both locally and in CI, and print the variables the tests read. Every variable that enables a skipped test SHALL be documented in one place.

#### Scenario: Local setup
- **WHEN** a developer runs the setup script and sets the variables it prints
- **THEN** the tests marked `integration` run locally without skips, apart from those that need an operating-system feature the machine lacks

#### Scenario: The environment is not committed
- **WHEN** the setup script has created its environment inside the repository
- **THEN** `git status` does not list it

### Requirement: Opt-in tests skip with what they need
A test that needs a library, browser or interpreter that is not configured SHALL skip, not fail, and its reason SHALL name the variable or setup step that enables it. A missing browser after the library is installed SHALL also skip with that reason.

#### Scenario: Browser library without its browser
- **WHEN** the configured web Python has Browser but no Playwright Chromium, and the output-files Browser test runs
- **THEN** the test skips with a reason that names `rfbrowser init` and `PLAYWRIGHT_BROWSERS_PATH`

#### Scenario: Web Python without the library
- **WHEN** the configured web Python has no Browser library
- **THEN** the Browser REPL tests skip with a reason that names the library, instead of failing inside the session
