# Spec Delta

## MODIFIED Requirements

### Requirement: Repeated failing runs point to rf_debug
When the same test fails in 3 consecutive runs of one caller in one project, and then on every 3rd, the response
instruction SHALL name the test and point to `rf_debug action='start'` to inspect the failure. Runs are server-mode
`rf_run` calls and runs reported with `rf_report`. The caller is the call's identity, and the project is the call's
root. A passing run or a different failure SHALL reset that test's count for that caller and project only.

#### Scenario: Third failing rerun
- **WHEN** `Order Total` fails in three consecutive `rf_run` calls
- **THEN** the third response's instruction says `Order Total failed in 3 runs in a row` and mentions `rf_debug`

#### Scenario: Third failing reported run
- **WHEN** an agent reports three failing runs of `Order Total` with `rf_report` on a client-mode server
- **THEN** the third `rf_report` response's instruction says `Order Total failed in 3 runs in a row` and mentions `rf_debug`

#### Scenario: Two developers do not share streaks
- **WHEN** `alice` reports two failing runs of `Order Total` and `bob` then reports one, on the same central server
- **THEN** no response carries the streak instruction, and `alice`'s next failing run does
