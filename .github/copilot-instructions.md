# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the
single source of truth for every coding agent working here (the module map,
"reuse before you write", the contracts, the tests that enforce them,
commands, the pre-commit checklist, the two-tool docs, git and PR rules).

Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- One package, `src/radtrax/`: differentiable radiative transfer in JAX and
  Equinox. It never imports plumax; geo carriers (geotoolz, georeader) arrive
  only through the `[geo]` extra. Search
  [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a
  helper, and port from plumax or geotoolz rather than rewrite.
- Keep the contracts in `.claude/rules/code.md`:
  - **forward-model components** are `eqx.Module`s; arrays are leaves,
    never static fields; protocols are abstract Equinox modules;
  - **derivatives** come from `jax.jacrev` / `jax.jacfwd`, and every public
    differentiable function has a finite-difference gradient test;
  - **swaths** are `eqx.filter_vmap` outside `jax.jacrev`;
  - **float64** for spectroscopy; no NaN gradients at safe values
    (double-where);
  - every exception derives from `RadtraxError` and its stdlib base.

The rules for every project:

- Every docstring `Examples:` block runs (`--doctest-modules`): the expected
  output must be what the code prints.
- Before committing, from the repo root: `uv run poe test`, `uv run poe test-docs`,
  `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`,
  `uv run poe typecheck`; `uv run poe capabilities` after a public API change. Lint the
  whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the
  test that reproduces it. Don't nitpick what ruff and the formatter handle.
- Coverage runs only in `uv run poe test-cov` and in CI (the 88 % gate fails a subset), so run part of the suite with plain pytest.
- Never push or merge to `main` unless told to; never replace an existing PR
  description, only append to it.
- Step-by-step recipes (guide page or notebook; pre-PR check; review) are plain Markdown
  in `.claude/skills/<name>/SKILL.md`, and the two review checklists in
  `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows
  [`CODE_REVIEW.md`](../CODE_REVIEW.md).
