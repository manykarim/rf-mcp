# Design

## Context

See proposal.md for why. The current state:

- **Skills layers.** rf-mcp serves skills from up to four layers:
  - project skill folders (`.robotframework/skills`, …);
  - `--skills-dir`;
  - the official `robotframework-plugins` skills (one folder per plugin);
  - the built-in skills.

  `resolve_skill_roots` returns them in that order, and the first folder with a given name wins. All the folders are flat: each direct subfolder holding a `SKILL.md` is one skill.
- **Provider.** `ProjectSkillsProvider` (`skills/provider.py`) picks the roots per request (pinned root, client roots or startup root). It keeps one fastmcp `SkillsDirectoryProvider(roots, reload=True)` per distinct root tuple and delegates the resource calls to it.
- **Separate folder scans.** Two functions scan the same folders on their own and decide nothing about validity:
  - `discover_skill_summaries` builds the instructions catalogue and the doctor list;
  - `served_skills` feeds the library skill pointers.

Spike results on 2026-12-03, from scratch environments with today's code:

| | fastmcp 4.1.8 (lock) | fastmcp 4.2.6 (fresh install) |
| --- | --- | --- |
| Provider used | `fastmcp.server.providers.skills` | `fastmcp.skills.provider` |
| One invalid project skill | served | `ValueError`: no skill readable |
| Listed resources, templates | 26, 13 | 178, 0 |
| `list_resources` tool result | 7,552 characters | 35,622 characters |
| `list_resources` / read time | about 83 ms | about 80 ms |
| Tool schemas and annotations | baseline | identical |
| `mypy src` | 47 errors | 47 (the import error changes form) |
| Full suite | 414 passed | 408 passed, 6 failed (3 from my setup, 2 shells without the env on PATH, 1 out-of-date `docs/MCP_TOOLS.md`) |

## Goals / Non-Goals

**Goals:**
- Use only fastmcp 4.2's public skills API (`fastmcp.skills.Skill` and `fastmcp.skills.provider`), so fastmcp 4.3's removal of the old path doesn't affect rf-mcp.
- One decision about which skills are served, shared by the provider, the catalogue, the pointers and doctor.
- `mypy src` clean, and kept clean by CI.

**Non-Goals:**
- **Skills extension (SEP-2640):** advertising `io.modelcontextprotocol/skills` and `skills/list`. rf-mcp's wrapping provider doesn't advertise it under 4.1.8 either; that is a separate change.
- **Nested skill folders:** fastmcp 4.2's `SkillsDirectoryProvider` serves `root/team/deploy/SKILL.md` as `skill://team/deploy/SKILL.md`. rf-mcp keeps its flat layers.
- **`flatten_optional` / `PlainOptionalSchemas`:** written for Python 3.10's nested Optional schemas and inert on 3.11 or newer. It stays as cheap insurance, and removing it is a separate cleanup.
- **Python 3.13 in the CI matrix**, and **stricter mypy modes** (`--strict`, `disallow_untyped_defs`).
- **The open changes:** `codex-small-context-hardening` and `bundle-agent-skills`.

## Decisions

### D1. Floors: `fastmcp>=4.2,<5` and Python 3.11 or newer (user decision, 2026-12-03)

The non-deprecated provider exists only from fastmcp 4.2, and fastmcp 4.2 requires Python 3.11. The alternative was `fastmcp>=4.1` with Python 3.10 kept. It would mean two provider code paths, each with different validity and listing behaviour. The 3.10 path would also be the one fastmcp removes in 4.3.

The upper bound stays `<5`, as decided in #144. The lock moves to 4.2.6. Re-resolving changes fastmcp and fastmcp-slim and collapses the Python 3.10 splits of aiofile, caio, httpcore2, httpx2, joserfc, tomli and uncalled-for. authlib and backports-asyncio-runner drop out.

### D2. A lenient catalogue provider over `Skill.from_directory`

`ProjectSkillsProvider` keeps its per-request root choice and its cache per root tuple. The object it delegates to becomes a subclass of `fastmcp.skills.provider.SkillCatalogProvider` whose `load_skills()` rescans the roots. This replaces `reload=True`; fastmcp calls `load_skills()` once per request.

One module-level scan, `scan_skills(roots) -> SkillScan`, walks the roots:
- in layer order;
- only direct subfolders with a `SKILL.md`, skipping hidden folders;
- calling `fastmcp.skills.Skill.from_directory` on each.

A folder that raises `ValueError` or `OSError` is recorded as invalid with the first line of the message, and its name stays free for the next layer. `SkillScan` holds `skills: dict[name, Skill]`, `folders: dict[name, Path]` and `invalid: list[(Path, reason)]`. `served_skills`, `discover_skill_summaries` and doctor use the same scan, so what the catalogue names is exactly what is served.

Alternatives:
- **fastmcp 4.2's `SkillsDirectoryProvider`.** It raises on any invalid folder, so one broken project skill would take down every skill, and it can't report which folders were left out.
- **Catching its `ValueError` and retrying with valid folders only.** The scan that sorts valid from invalid folders, `_scan_skill_roots`, is private.
- **Validating with rf-mcp's own frontmatter parser.** It would drift from what fastmcp accepts. `Skill.from_directory` is the source of truth for what can be served.

Cost: the spike scanned all 13 skills, 178 files, in about 70 ms. A whole `list_resources` call takes about 80 ms on both versions, because the 4.1 provider's `reload=True` rescanned too.

Warnings: the server logs one warning per invalid folder the first time it is seen, not on every request.

### D3. Compact listing in the wrapper

`ProjectSkillsProvider._list_resources` keeps resources whose URI ends in `/SKILL.md` or `/_manifest`. `_get_resource` still delegates unfiltered, so any file of a served skill can be read by URI. `_list_resource_templates` returns nothing: 4.2 serves files as concrete resources.

The doc generator loses its "Resource templates of the built-in skills" line. Its skills paragraph says instead that each skill's `_manifest` names its files.

Alternatives:
- **Keep the full listing:** 35,622 characters per `list_resources` call, which costs small context windows.
- **A `SkillManifestProvider` subclass that controls listing:** more code for the same result.

### D4. SDK v2 names for `ToolAnnotations`

Write `ToolAnnotations(read_only_hint=..., destructive_hint=..., idempotent_hint=..., open_world_hint=...)`. With fastmcp 4.2, MCP SDK 1 can't be installed (`mcp>=2.3`). SDK 1 stored unknown snake_case fields as extras and serialized them as is, which would have silently dropped the annotations. The spike found the published (camelCase) annotations identical.

### D5. `CaseInsensitive` marker instead of `tolerant_literal(...)`

`args.CaseInsensitive` implements `__get_pydantic_core_schema__(source, handler)`. It reads the allowed values from the `Literal` it annotates and wraps the handler's schema in a before-validator that maps case-insensitive matches to the declared value. The current `_case_insensitive` does exactly that.

Uses become `Annotated[Literal[...], CaseInsensitive()]`, including `Target`, `Shell`, `StopScope` and the five `action` parameters. mypy then sees ordinary `Literal` types. In the spike, the tool schemas and annotations of all tools were byte-identical, `"ID"` and `" Project "` were accepted, and `"nope"` was rejected.

Alternative: an `if TYPE_CHECKING:` branch with plain `Literal` aliases. It would need two definitions of every type kept in sync, and the inline `action` annotations would still need a runtime function call.

### D6. Typing fixes for the remaining errors

- **`session_runner.py`:** `kw: dict[str, Any] = dict(...)` and `run_options: dict[str, Any] = dict(...)`. These dicts only forward the caller's own typed parameters, so a `TypedDict` would repeat signatures for no gain. The client-mode branch, which returns early, names its text `client_instruction`, so the later `instruction: str | None` is its only declaration.
- **`cli_runner.py`:**
  - `profiles` is narrowed with a local variable;
  - `children` is typed as `Iterable[tuple[Any, Any]]`;
  - the filtered notes get a new name typed `list[str]`.
- **`hints/`:**
  - `default_factory=lambda: list[HintTarget](["runtime"])`, or a typed helper;
  - the loader keeps only `runtime` and `static` and rejects anything else with the same `ValueError` path that custom hint errors use today. Today pydantic rejects it.
- **`provider.py`:** the import fallback is removed by D1/D2.
- **Found with `python_version = "3.11"`:**
  - `environment.py` reads `dist.name` instead of `dist.metadata.get("Name")`, which the typed `PackageMetadata` lacks;
  - `official.py` drops a `type: ignore` that became unused because `robotframework-plugins` is a required dependency.

### D7. mypy configuration and a CI type-check job

`[tool.mypy]` in `pyproject.toml`:
- `files = ["src"]`;
- `python_version = "3.11"`;
- `warn_unused_ignores = true`;
- the default (non-strict) checks.

A new `typecheck` job in `ci.yml` (ubuntu-latest, Python 3.11, `uv sync --group dev`, `uv run mypy`) fails on any error. It is separate from the `quality` job. The `ci-quality-scanning` rule that findings never fail the build covers that quality analysis; the type check is a correctness gate like the tests (see the delta spec).

Alternative: a step inside the test matrix. That would run nine times for one result.

### D8. Dropping Python 3.10

- **Packaging:** `requires-python = ">=3.11"` and ruff `target-version = "py311"`. In the spike, ruff with the selected rules found nothing new.
- **CI:** the matrix keeps `'3.11', '3.12'`.
- **Docs:** README and GETTING_STARTED say "Python 3.11+". The release notes file for v2.0.0 already claims "3.10 to 3.12 are tested", so its line changes to 3.11 to 3.12, because 2.0 isn't released yet.
- **Code:** the three `# noqa: UP017 (Python 3.10)` comments in `official.py` can use `datetime.UTC`.

## Risks / Trade-offs

- **Skills that 4.1 served are now rejected.** A project skill disappears when it has a mismatched folder name, no `description`, or frontmatter that isn't valid YAML. The last case most often comes from an unquoted `: ` inside a description, such as `description: Use when: writing tests`. 4.1 parsed such frontmatter loosely, and the implementation found it in this repo's own test fixture. Mitigation:
  - a warning at startup;
  - doctor names the folder and the reason, taken from fastmcp;
  - the next layer's skill of the same name is served.
- **fastmcp 4.3 changes the public skills API.** `<5` allows 4.3, and `uv tool install` resolves fresh. Mitigation:
  - only documented public names are used (`Skill.from_directory`, `SkillCatalogProvider.load_skills`);
  - the installability job builds with fresh resolution;
  - the risk is recorded here, and the bound can be tightened if 4.3 breaks.
- **Per-request rescans.** The cost is unchanged from today (about 80 ms per call in both spikes). Mitigation, if it matters later: cache by the folders' modification times. Not now.
- **Python 3.10 users can't upgrade.** Python 3.10 is past end of life. Their resolver keeps them on the last rf-mcp that supports 3.10, today 0.36.x on PyPI.
- **Stacked on #167.** If #167 changes before it merges, this branch needs a rebase. Both touch `provider.py` in different functions.

## Migration Plan

1. Merge #167, then this change.
2. `uv sync` picks up fastmcp 4.2.6.
3. Users run `rf-mcp doctor` once to see any skill folders that are now rejected.
4. Rollback: revert the merge commit. The lock returns to 4.1.8, and nothing persistent changes.
