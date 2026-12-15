# Spec Delta

## MODIFIED Requirements

### Requirement: Verified library cookbooks as skill references
The built-in skills SHALL carry verified library cookbooks as `references/` files or companion skills: locators (including shadow DOM and iframes) for Browser, SeleniumLibrary and AppiumLibrary; RequestsLibrary for REST, SOAP/XML and GraphQL; and an intent-to-keyword and library-chooser table replacing `get_locator_guidance`, `intent_action` and `recommend_libraries`. An automated test SHALL execute every snippet, and CI SHALL run it with the libraries installed.

#### Scenario: Shadow DOM and iframe cookbook
- **WHEN** an agent reads the locator cookbook
- **THEN** it learns, per library: Browser CSS/text/role pierce open shadow roots but XPath does not; iframes need `>>>` (nested, cross-origin, iframe inside a shadow root, shadow root inside an iframe); `Get Aria Snapshot` shows each iframe only as `- iframe`, so snapshot `<frame> >>> body`; SeleniumLibrary needs `shadow_root` or a deep-query JavaScript helper and `Select Frame` / `Unselect Frame`; and closed shadow roots need a workaround: force `attachShadow` open (Browser: recreate the element, which resets its state; Selenium/Chrome: CDP script before load) or, in Selenium/Chrome, read them via CDP `DOM.getDocument(pierce=true)` and `DOM.performSearch` while clicking by offset inside the host

#### Scenario: RequestsLibrary cookbook
- **WHEN** an agent reads the RequestsLibrary cookbook
- **THEN** it learns to import the library in the REPL first, to pass dictionaries (`${{ {...} }}` or `Create Dictionary` with `${7}` numbers) instead of JSON text for `json=` and `headers=`, to build nested payloads from inner dictionaries, to use `expected_status` for negative tests, to do arithmetic inside `${{ }}` with `precision=2` for money, and that `Run Keywords` cannot assign
- **AND** it learns to explore an API without a schema by sending with `expected_status=any` and logging the body (an `HTTPError` message hides it), and to send forms with `data=`, files with `files=` and query strings with `params=`
- **AND** for SOAP it learns to build the envelope in one cell with `Catenate SEPARATOR=`, that faults arrive as HTTP 500, and that `Parse XML` strips namespaces so XPaths use plain element names below `Envelope`
- **AND** for GraphQL it learns to keep the query in a variable, to pass `variables` as a dictionary, and that errors arrive with status 200 so a test asserts that `errors` is absent

#### Scenario: Generated API tests pass when run alone
- **WHEN** an agent follows the cookbook and the authoring loop to write a suite of API tests
- **THEN** each test creates the records it needs through a keyword instead of receiving ids from an earlier test via `Set Suite Variable`, and every test passes when run alone by longname or as a rerun of failed tests

#### Scenario: Snippets are verified against a fixture
- **WHEN** the CI integration job runs the test suite
- **THEN** every cookbook snippet runs against a local fixture page (open, nested and closed shadow roots; same-origin, nested and cross-origin iframes; an iframe inside a shadow root; a shadow root inside an iframe) or a local API fixture (REST, SOAP and GraphQL), and a snippet that stops working, or is skipped, fails the build

#### Scenario: Snippets without their library outside the integration job
- **WHEN** the test suite runs where Browser, SeleniumLibrary or RequestsLibrary, a browser, or the API fixture's packages are not available
- **THEN** the affected snippets are skipped with a reason that names the variable or setup step that enables them, and the run does not fail
