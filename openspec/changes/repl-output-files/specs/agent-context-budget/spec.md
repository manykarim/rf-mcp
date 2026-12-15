## ADDED Requirements

### Requirement: Large logged output is saved to files
When output files are enabled, a `send`, `wait` or `result` response of `rf_repl` or `rf_debug` SHALL write each log message longer than 1,500 characters in full to a new file in the session's folder. Inline it SHALL keep a stand-in: the reduced snapshot for an aria snapshot, otherwise the first lines up to 300 characters and the full size. The stand-in SHALL end with the file's absolute path and a one-line search hint.

#### Scenario: Large snapshot
- **GIVEN** output files are enabled
- **WHEN** a send returns a 3,300-character aria snapshot
- **THEN** the response holds the reduced snapshot and the path of a `.yml` file with the whole snapshot

#### Scenario: Logged page source
- **GIVEN** output files are enabled
- **WHEN** a send runs SeleniumLibrary's `Log Source` on a 48,000-character page
- **THEN** the response holds the first lines of the source, its size, the path of a `.html` file with the whole source and a hint to search it, and not the rest of the source

#### Scenario: Small output
- **WHEN** a send returns a 300-character snapshot or a short log message
- **THEN** the response holds it inline unchanged and no file is written

#### Scenario: Output over the cap
- **GIVEN** output files are enabled
- **WHEN** a send logs a 200,000-character AppiumLibrary element tree
- **THEN** the file holds the whole tree, and the response stays under the output cap without cutting the stand-in

### Requirement: Returned values cut by the REPL are saved to files
robotcode's REPL echoes a returned or assigned value cut to about 200 characters. When output files are enabled and an `rf_repl` part passes with such a cut echo, the system SHALL save in full the part's last returned value and each variable the part assigned, using one more statement run in the session after the part. That statement SHALL leave `${_}` unchanged, and its own output SHALL NOT appear in the response. The echo SHALL be replaced by a stand-in as for log messages.

#### Scenario: Browser page source
- **GIVEN** output files are enabled
- **WHEN** a send runs `Get Page Source` and the source is 48,000 characters long
- **THEN** a `.html` file holds the whole source, and the response holds its first lines, size, path and a search hint instead of the 200-character echo

#### Scenario: Assigned value
- **WHEN** a send runs `${rows}=    Evaluate JavaScript    ${None}    () => [...]` and the list has 300 items
- **THEN** a `.json` file holds all 300 items, and `${rows}` and `${_}` hold the same values as before

#### Scenario: Value in the middle of a send
- **WHEN** a send runs `Get Page Source` without assigning it, followed by `Get Title`
- **THEN** only the title can be saved, and the stand-in for the cut source says to assign the value to a variable to have it saved

### Requirement: Saved output files are searchable text
A saved file SHALL hold its value once, as text an agent can search line by line. A string SHALL be written as its text, not as a Python literal. A dictionary or list SHALL be written as indented JSON when it converts, and as its text otherwise. HTML or XML with a line longer than 1,000 characters SHALL get a line break before each tag. The file extension SHALL follow the content: `.yml`, `.html`, `.xml`, `.json` or `.txt`.

#### Scenario: String value
- **WHEN** the saved value is the page source string
- **THEN** the file starts with `<html` on its first line, with no quotes and no `\n` escapes

#### Scenario: Minified HTML
- **WHEN** the saved page source is one line of 40,000 characters
- **THEN** each tag in the file starts a new line, so searching for an `id` returns that element's line and not the whole page

### Requirement: Output files are used only where the agent can read them
Output files SHALL be enabled by default when the server runs on stdio, and disabled on HTTP and SSE, whatever address they are bound to. A setting (`--output-files on|off|auto`, environment variable `RF_MCP_OUTPUT_FILES`) SHALL override the default. When output files are disabled, and in client mode, no file SHALL be written, no extra statement SHALL run, and large snapshots SHALL be reduced as before, with `rf_repl action="find"` named as the way to the details.

#### Scenario: Remote server
- **GIVEN** the server runs on HTTP bound to `0.0.0.0`
- **WHEN** a send returns a 3,300-character snapshot
- **THEN** the response holds the reduced snapshot and a note naming `find`, and no file is written

#### Scenario: Loopback server behind a proxy
- **GIVEN** the server runs on HTTP bound to `127.0.0.1`
- **WHEN** a send returns a 3,300-character snapshot
- **THEN** no file is written

#### Scenario: Shared volume
- **GIVEN** the server runs on HTTP bound to `0.0.0.0`, started with `--output-files on`
- **WHEN** a send returns a 3,300-character snapshot
- **THEN** the full snapshot is saved to a file and the response names its path

### Requirement: Saved output files stay bounded
The files of a session SHALL live in `rf-mcp/<session id>/` inside the project's robotcode output folder. The `rf-mcp` folder SHALL contain a `.gitignore` that ignores everything in it. A session SHALL keep its newest 50 files. When a file cannot be written, the response SHALL show the output as if files were disabled and add a warning.

#### Scenario: Git status stays clean
- **WHEN** a session has saved files in a project under git
- **THEN** `git status` does not list them

#### Scenario: Disk error
- **GIVEN** the output folder is read-only
- **WHEN** a send returns a 3,300-character snapshot
- **THEN** the response holds the reduced snapshot, names `find`, and warns that the file could not be written

### Requirement: Saved output files end with their session
Stopping a session SHALL remove its folder. Starting or stopping a session, and starting the server, SHALL remove the folders of sessions that robotcode no longer lists. When robotcode cannot list its sessions, only folders not written to for more than one day SHALL be removed.

#### Scenario: Session stopped
- **WHEN** the agent stops a session that saved 12 files
- **THEN** that session's folder no longer exists

#### Scenario: Session ended without a stop
- **GIVEN** a session saved files and then ended by its idle timeout
- **WHEN** another session starts or stops, or the server starts
- **THEN** the ended session's folder no longer exists

## MODIFIED Requirements

### Requirement: Large snapshots are reduced in concise output
In concise output, a `Get Aria Snapshot` result longer than 1,500 characters SHALL be reduced to its interactive, landmark and heading lines (buttons, links, form controls, options, tabs, dialogs, forms, headings, iframes and their names). A note SHALL give the number of hidden lines and say how to see them: search the saved file when output files are enabled, `rf_repl action="find"` otherwise. The note SHALL NOT offer an unfiltered output mode. Results up to 1,500 characters SHALL be returned unchanged.

#### Scenario: Big form snapshot
- **WHEN** a send returns a 3,300-character snapshot with 40 form controls and many text lines
- **THEN** the concise response keeps all 40 control lines, hides the text lines, and notes how many lines were hidden and how to find them

#### Scenario: Small snapshot
- **WHEN** a send returns a 300-character snapshot
- **THEN** the concise response contains it unchanged

#### Scenario: Note names the file
- **GIVEN** output files are enabled
- **WHEN** a snapshot is reduced
- **THEN** the note names the saved file and a search command, and does not mention `output="full"`
