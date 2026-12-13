# Spec Delta

## MODIFIED Requirements

### Requirement: OpenTelemetry trace spans for robotcode operations and hinting
The system SHALL emit OpenTelemetry trace spans under the `rf-mcp` tracer nested beneath FastMCP's `fastmcp` server spans, recording attributes for `rf_mcp.operation`, `rf_mcp.execution_mode` (`server` or `client`), `rf_mcp.profile`, `rf_mcp.exit_code`, `rf_mcp.hints_count`, and `enduser.id` with the caller identity (`anonymous` without authentication). No span SHALL record a token.

#### Scenario: Child span recorded for rf_analyze execution
- **WHEN** an agent invokes `rf_analyze` while an OpenTelemetry `TracerProvider` is active
- **THEN** the system records a parent FastMCP `tools/call rf_analyze` span and a child `rf_mcp.analyze` span with `rf_mcp.execution_mode` and `rf_mcp.exit_code` attributes

#### Scenario: Span carries the caller identity
- **WHEN** the developer `alice` calls `rf_run` on a server with a tokens file while a `TracerProvider` is active
- **THEN** the `rf_mcp.run` span has `enduser.id="alice"` and no attribute holds her token
