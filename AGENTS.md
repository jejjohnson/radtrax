# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

`radtrax` (formerly rtmx) is the GeoStack's differentiable radiative transfer
package for methane and multi-gas remote sensing: a forward model
$y = F(x)$ from an atmospheric state to what a sensor measures, written in
JAX and Equinox so that every Jacobian a retrieval needs,
$K = \partial F / \partial x$, comes from automatic differentiation. The
design is *radtrax · 3* in the GeoStack docs
(`docs/geomodels/radtrax/03_design.md` in jejjohnson/geostack); the moves
into it are *package boundaries* (`docs/geomodels/package_boundaries.md`).

Other packages build on it (plumax first), so **the package is a library of
primitives**: new code composes what is here, and anything new lands where
the next person will find and reuse it.

It is one package, `src/radtrax/`. Its public API is every name in a public
module's or subpackage's `__all__`, each at one public home
([`docs/api/capabilities.md`](docs/api/capabilities.md) lists them); the
package root, `radtrax.__all__` in `src/radtrax/__init__.py`, re-exports only
the headline names (the exceptions, `ForwardModel`, `unit_absorption_target`).
It holds v0, the layered forward
model, in the layout below (issues #1–#4 are the wave epics of v0, #100 is
v1's), and `tests/test_public_api.py` fails if the layout drifts:

The module map is in [`.claude/rules/code.md`](.claude/rules/code.md).

### Boundaries

These are the package-boundaries rules that apply here; break one and the
GeoStack package graph gets a cycle.

- **radtrax never imports plumax**, not even lazily. Radiative transfer does
  not know about plumes; plumax's plume-to-radiance coupling imports radtrax.
  An import-linter contract (`[tool.importlinter]` in `pyproject.toml`)
  checks it.
- **Layers point down: GeoModels → GeoML → Numerics.** radtrax is a
  GeoModels package (the layers and tiers are geostack's dependency graph;
  `tests/test_dependency_rules.py` is generated from it). It may depend on
  Core (functax, its Legendre basis, #106), on Numerics (gaussx, lineax,
  optimistix), on GeoML (vardax holds the variational machinery radtrax
  customises, #109, through `radtrax[var]`) and on GeoStack (georeader,
  geotoolz, pipekit-ops, through `[geo]`). Nothing in Numerics or GeoML may import
  radtrax. finitevolX and spectraldiffx are Numerics too, and radtrax may
  use them, but it does not today: a layer grid is three arrays and a band
  integration is a matrix product. plumax and somax share radtrax's
  GeoModels tier, so neither may be imported.
- **Geo carriers arrive through extras.** `radtrax[geo]` adds georeader
  (with the `openpyxl`, `tqdm` and `typing-extensions` it needs but does not
  declare), geotoolz and pipekit-ops; the base install stays JAX-only, with
  pipekit-array, pure Python, as the array backend of geophysix and radiomax. The
  dev group installs `radtrax[geo,hitran]`, so CI runs the geo and HAPI tests. Code in `geo/` imports only
  public geotoolz names, never `geoops._src`.
- **Optional dependencies are lazy.** Anything behind an extra (`hitran`,
  `geo`, `bayes`) is imported inside the function that needs it,
  and a missing extra raises an `ImportError` that names the extra.

Whatever the package, dependencies point one way. When other projects build
on it, list them here and keep their imports working: a rename or removal of
a public name goes through a deprecation (the old name keeps working with a
`DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | Module map, What it is built on, Reuse before you write, The contracts, Python |
| `tests/**`, `lean/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Proofs, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a helper, a solver or a covariance, find out whether it
exists:

1. **Search the capability index.**
   [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every
   public name once, at its public home, with a one-line summary. It is
   generated (`uv run poe capabilities`) and checked by
   `tests/test_capabilities.py`, so it is current.
2. **Search the stack.** Much of radtrax is ported, not written: plumax's
   `radtran`, `hapi_lut`, `assimilation` and `matched_filter`, and geotoolz's
   `matched_filter` and `plume.SBMP`. Port with tests, do not rewrite.
3. **If it is missing, add it to the module that owns the concept**, at the
   lowest layer every caller can reach, not inline in the one caller you
   have today.
4. **One object, one name.** A name means one thing across the package and
   its submodules (`tests/test_capabilities.py`); a deliberate exception is
   listed with its reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

The five extension-point recipes each cover one protocol: the abstract base,
shapes, float64, the gradient check, tests, the API page and the capability
index, and end in the same checklist.

Downstream users get the package's guidance through `docs/llms.txt`
(copied to the site root by `ROOT_FILES` in `scripts/build_docs.py`); update
it when the public API or the headline usage changes. A Claude Code plugin
for downstream packages follows once the public API exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier: unmarked tests and doctests, no coverage
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier but the proofs
uv run poe test-proofs          # the Lean proofs in tests/proofs (needs elan)
uv run poe test-cov             # every test but the proofs, with coverage and the 88 % gate
uv run poe lint                 # ruff check .   (entire repo)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check src/radtrax scripts (what CI runs)
uv run poe capabilities         # regenerate docs/api/capabilities.md
uv run poe docs                 # build both docs halves into public/ and check every link
uv run poe docs-check           # strict validation of both halves, no themed render
uv run poe docs-api             # Zensical API reference only (zensical build --strict)
uv run poe docs-serve           # build, then serve public/ at :8000
uv run poe precommit            # every pre-commit hook on every file
uv run poe build                # wheel + sdist into dist/
```

Coverage runs only in `uv run poe test-cov` and in CI, and a partial run with coverage never reaches the 88 % gate, so run part of the suite with plain pytest:

```bash
uv run pytest tests/test_exceptions.py -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes
   `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`.
   Never lint a subdirectory: `ruff check src/radtrax/` misses errors CI
   catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check src/radtrax scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api`
   page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`:
   `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push
  to main", "merge to main"). Work on a feature branch and commit locally;
  never run `git push` unless asked. "Merge the branch" means push the
  feature branch, not merge into `main`. Confirm before any action that
  affects a shared branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(spectroscopy): add …`); CI validates PR titles
  (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`,
  `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking
  changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please (`release-please-config.json`): it
  bumps the version and writes `CHANGELOG.md` from the `feat`, `fix`,
  `perf` and `revert` commits; don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** An agent
  called for a small follow-up tends to write a fresh description scoped to
  its own work and silently discard the rest: read the existing description
  first and only append checklist items or update their status. Change the
  title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the
  label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues. Draft a whole wave of issues from
`docs/templates/wave-backlog.md` (see `docs/contributing.md`).
