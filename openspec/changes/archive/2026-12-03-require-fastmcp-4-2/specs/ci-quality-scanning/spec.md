## ADDED Requirements

### Requirement: Type errors fail the build
CI SHALL type-check the project source with a type-check configuration declared in the repository, at the oldest supported Python version. Any type error SHALL fail that check, the same way a failing test fails the build. This check is a correctness gate, separate from the quality analysis. The quality analysis keeps reporting findings without failing the build.

#### Scenario: A type error fails the check
- **WHEN** a pull request introduces a call that passes an argument of the wrong type, for example a tool annotation keyword that the MCP SDK does not define
- **THEN** the type-check job fails and names the file and line

#### Scenario: A clean source passes
- **WHEN** the project source has no type errors
- **THEN** the type-check job succeeds

#### Scenario: The configuration is in the repository
- **WHEN** a contributor runs the type checker locally without arguments
- **THEN** it checks the same files with the same settings as CI
