# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here.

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

| Module | Owns | Lands in |
|---|---|---|
| `exceptions.py` | `RadtraxError`, the base of every error, and one subclass per kind of failure (`ShapeError`, `GridError`, `ParameterError`, …) | now |
| `forward_model.py` | `ForwardModel`: state → opacity → solver → instrument, per pixel (#37); its matched-filter target, `unit_absorption_target`, lives in `retrieval/matched_filter/target.py` | now |
| `atmosphere/` | `state`: `AtmosphericState`; `hydrostatics`: `layers_from_levels`; `afgl`: the AFGL US Standard profile (#32); `gas`: ideal-gas constants, `number_density`; `geometry`: `ViewingGeometry`, the JAX geometry surfaces and solvers take (#35), with its spherical-shell `layer_air_mass` (#104); the air masses are `radiomax.geometry`'s (#325) | now |
| `spectroscopy/` | `opacity`: the `OpacityProvider` protocol and `TableOpacity`, per-layer τ (L, G) bilinear in (ln p, T) (#33); `tables`: single-slab cross-section interpolation, Beer–Lambert transmittance, the plume ratio spectrum; `table_cache`: v0's tables in the user cache, `load_opacity`; `solar`: `solar_irradiance`, E₀ on the model grid from the TSIS-1 HSRS fetched once into the same cache (#107); the Earth–Sun distance is `radiomax.geometry`'s (#326); `synthetic`: the synthetic methane spectra (radtrax · 3's Voigt table, radtrax · 1/2's Sentinel-2 spectrum) for docs, notebooks and tests (#115); `hitran/`: offline table building through HAPI (`[hitran]`, `python -m radtrax.spectroscopy.hitran GAS ...`) | ported (#20); `opacity`, `table_cache` (#33, #34) |
| `optics/` | `properties`: `OpticalProperties`, τ (L, G) on its grid between opacity and solver (#35); Rayleigh, aerosols, delta-M from v3 | now |
| `radiometry/` | `brightness`: `band_planck_radiance` and `band_brightness_temperature`, through any `Instrument` by Newton with implicit differentiation (#248). Planck's law, its views and the monochromatic brightness temperature are `radiomax.thermal`'s (#324); below every stage that emits or measures (#246) | now |
| `solvers/` | `beer_lambert`: the `RTSolver` protocol and `BeerLambert`, radiance (G,) from optics, surface and geometry (#35); scattering solvers from v3 | now |
| `surface/` | `lambertian`: the `Surface` protocol and `Lambertian` (#35); `polynomial`: `PolynomialAlbedo`, a Legendre-series albedo in ν (#106); `ross_li`: `RossLi` (#105), on `radiomax.retrievals`' kernels (#325) | now |
| `instrument/` | `spectral`: the `Instrument` protocol (linear in radiance, `response_matrix`, #248) and `BandInstrument`, JAX band integration with a spectral shift (#36), and `GaussianInstrument`, Gaussian bands shifted analytically in cm⁻¹ or nm (#96); `srf`: the one SRF band integration (exact Gaussian FWHM, #28), whose matrix `BandInstrument.from_srf` takes; `psf`: JAX point-spread and ground-sampling operators; `noise`: the `NoiseModel` protocol, `DiagonalNoise`, `SNRNoise` and `NEdTNoise` (NEΔT through ∂B̄/∂T, #249) as lineax diagonal operators (#108) | ported (#21); `spectral` (#36); `noise` (#108) |
| `slab/` | plumax's single-slab Beer–Lambert models (exact, Maclaurin, Taylor), the nB table (relative to a background column, #36), observation config; v0's regression oracle | ported (#21) |
| `retrieval/` | `var3d/`: 3D-Var (observation operator, B, control transforms, three solvers, diagnostics); `matched_filter/`: the one core (backgrounds, clusters, streaming, targets from the observation operator and from `ForwardModel`, xarray I/O); `mbmp`: the Sentinel-2 MBMP signal (#30) and the multi-pass family with scale factors, `sbmp_signal`, `mbsp_signal`, `mbmp_signal`, `background_mask` (#111); `band_table`: `BandTable`, a band observable against the enhancement with a monotone inverse, from any observable or the forward model (#112); `absorption/`: the absorption-shape test, plume-agnostic: `AbsorptionWindow`, `transmittance_table`, `pair_pixels` on two flat pixel-index sets, `ratio_spectrum`, `fit_transmittance` and `d_norm` (`plumax.vetting` runs it on plume candidates) | ported (#22, #23); `absorption/` (#147, #153) |
| `geo/` | `sentinel2_srf`: Sentinel-2 SRFs from georeader's bundled table (#28), and `sentinel2_band_responses`, its raw B11 and B12 responses on a grid (#115); `sentinel2`: `sentinel2_instrument`, `sentinel2_geometry` and `sentinel2_radiance`, an L1C image as a `BandInstrument`, a per-pixel `ViewingGeometry` and TOA radiance (#120); `emit`: `emit_instrument` and `emit_geometry`, an `EMITImage` as a `BandInstrument` with Gaussian bands and a per-pixel `ViewingGeometry` from its obs file (#114); `landsat`: `landsat_srf`, `landsat_instrument`, `landsat_radiance` and `landsat_geometry`, Landsat 8/9 OLI B6 and B7 from the USGS RSRs bundled in `geo/data`, L1 radiance from the MTL rescaling and geometry from the Collection 2 angle bands, no extra needed (#121), and TIRS B10 and B11 with band radiance per µm (`per_um=True`) and their NEΔT as `landsat_noise`, `LANDSAT_NETD_K` and `LANDSAT_CALIBRATION_K` (#225); `ecostress`: `ecostress_bands`, `ecostress_srf`, `ecostress_instrument`, `ecostress_noise`, `ecostress_radiance` and `ecostress_geometry`, ECOSTRESS's five TIR bands and its three-band mode (B2, B4, B5) from the science team's SRFs bundled in `geo/data`, band radiance per µm, NEΔT (the 0.1 K requirement) as an `NEdTNoise`, L1B radiance and per-pixel geometry from the L1B_GEO angles, no extra needed (#226); `matched_filter`: pipekit operators on GeoArrays around the one core (#29), with `UnitAbsorptionTarget`, `ForwardModel`'s target as an operator (#98); `mbmp`: the MBMP operator, geotoolz's former SBMP (#30), with `scale_factors`, and the `SBMP` and `MBSP` operators (#111) (`[geo]`) | ported (#28–#30) |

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
  dev group installs `radtrax[geo]`, so CI runs the geo tests. Code in `geo/` imports only
  public geotoolz names, never `geoops._src`.
- **Optional dependencies are lazy.** Anything behind an extra (`hitran`,
  `geo`, `bayes`) is imported inside the function that needs it,
  and a missing extra raises an `ImportError` that names the extra.

Whatever the package, dependencies point one way. When other projects build
on it, list them here and keep their imports working: a rename or removal of
a public name goes through a deprecation (the old name keeps working with a
`DeprecationWarning` that names the replacement for at least one release).

## What it is built on

Each foundation brings a rule. Breaking one runs fine on one pixel and fails
on a swath, under `jit` or in CI.

| Foundation | The package uses it for | The rule it brings |
|---|---|---|
| **JAX** | every forward model and its derivatives | Pure functions of arrays; no Python side effects or data-dependent Python control flow inside traced code. Float64 for spectroscopy (`jax_enable_x64`; `tests/conftest.py` sets it). |
| **Equinox** | modules for state (tables, SRFs, profiles, noise models) | Arrays are leaves, never `eqx.field(static=True)` (Equinox warns and hashing breaks under `filter_jit`); choose what is not differentiated with `eqx.partition` or `jax.lax.stop_gradient`. |
| **jaxtyping** | shape annotations on every public array argument | Name dimensions once and reuse them (the vocabulary is under "Shapes" below); the test suite checks every shape at run time. |
| **lineax**, **optimistix** | linear solves, fixed points, Gauss–Newton and Levenberg–Marquardt with `ImplicitAdjoint` | Use them rather than hand-written iterations; JAXopt is unmaintained. |
| **gaussx-sketch**, **gaussx-linalg**, **gaussx-infer** | structured covariances (`LowRankUpdate`, Woodbury), block-tridiagonal solves | A structured operator, never a dense inverse; `gaussx_linalg.solve` dispatches on structure. |
| **NumPy**, **xarray** | offline table building and I/O | Off the gradient path only; nothing differentiable is NumPy. |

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

| You are about to write… | Use instead |
|---|---|
| `jnp.linalg.inv(S) @ v`, a Woodbury identity by hand | `gaussx` operators and `gaussx_linalg.solve` |
| A Gauss–Newton or Levenberg–Marquardt loop | `optimistix.GaussNewton` / `LevenbergMarquardt` (`ImplicitAdjoint`) |
| A fixed-point iteration | `optimistix.FixedPointIteration` |
| L-BFGS for a MAP retrieval | `optax.lbfgs` (`[bayes]`) |
| A tridiagonal or block-tridiagonal solve | `lineax` (scalar bands) or `gaussx_linalg.BlockTriDiag` (blocks) |
| A Jacobian written by hand | `jax.jacrev` / `jax.jacfwd`; keep a hand Jacobian only as a test oracle |
| A loop over pixels | `eqx.filter_vmap` outside `jax.jacrev` |

## The contracts

Everything composes because it keeps these contracts.

### 1. Forward-model components

- **Modules carry state; functions carry transforms.** A table, a line
  list, an SRF or a noise covariance is an `eqx.Module`; a Voigt profile, a
  Chapman factor or a delta-M scaling is a function.
- **Protocols at the seams.** `OpacityProvider`, `RTSolver`, `Surface`,
  `Instrument` and `NoiseModel` are abstract Equinox modules
  (`eqx.AbstractVar` fields and `abc.abstractmethod` methods on the base,
  concrete fields on the subclass), so `filter_jit` compiles each
  combination.
- **`vmap` outside `jacrev`.** A swath is a `filter_vmap` over pixels of a
  per-pixel Jacobian, never a Jacobian of a batch.
- **Gradients are tested.** Every public differentiable function has a test
  comparing `jax.jacrev` against central finite differences:
  `from _gradcheck import assert_gradients_match` in a test module
  (`tests/_gradcheck.py`; rtol 1e-6 on a float64 reduced state by default).

### 2. Numerics

- **Float64** for line-by-line and table opacity; float32 moves line
  centres by a visible fraction of a Doppler width.
- **No NaN gradients from safe values.** A branch that is 0/0 at a point
  (e.g. $\mu = \mu_0$) uses the double-where pattern: a safe denominator in
  the branch not taken, or `jnp.where` still propagates the NaN.
- **Units in names or docstrings**: wavenumbers in cm⁻¹, columns in
  molecules/cm² or kg/m², pressures in Pa unless the name says otherwise.

### 3. Exceptions

- Every error derives from `RadtraxError` **and** the closest
  standard-library exception, so `except ValueError` keeps working. A new
  error goes into `exceptions.py`, is exported, and is tested in
  `tests/test_exceptions.py`.
- Raise an existing class from `exceptions.py` rather than a built-in;
  `tests/test_exceptions.py` scans `src/radtrax` and fails on any
  `raise ValueError` (or other built-in) outside its allow-list. Checks
  under `jit` (`eqx.error_if`) raise a `RuntimeError` at run time
  (`equinox.EquinoxRuntimeError` under `eqx.filter_jit`,
  `jax.errors.JaxRuntimeError` under `jax.jit`); say so in the docstring.

### 4. Shapes

- Every public function and method annotates its array arguments and
  returns with a jaxtyping shape (`Float[Array, " B"]`), callables
  included (`Callable[[Float[Array, " N"]], Float[Array, " B"]]`).
  `tests/test_annotations.py` checks it, and jaxtyping's pytest hook
  (`--jaxtyping-packages=radtrax,beartype.beartype` in `addopts`) checks
  the shapes themselves on every test run.
- Quote every dimension string, with a leading space when it would
  otherwise parse as Python (`" B"`, `" B *shape"`): ruff's UP037 unquotes
  such a string into an expression (`B * shape`). Don't write `...` or `"..."`; use a named variadic such as
  `"*shape"` (element-wise functions take and return
  `Float[ArrayLike, "*shape"]`) or `"*batch"`.
- A name with a leading `_` (`"*_batch B"`) is not checked across
  arguments; use it for the items of an iterable whose shapes differ.
- When a shape recurs in a module, give it an alias
  (`Spectrum = Float[np.ndarray, " B"]`).
- The names, reused everywhere:

  | Name | Axis |
  |---|---|
  | `L` | atmospheric layers (`L1` = `L + 1` levels) |
  | `G` | wavenumbers of the model grid |
  | `Ghr` | the high-resolution grid an SRF integrates over |
  | `B` | instrument bands |
  | `P`, `T` | pressures and temperatures of a cross-section table |
  | `H`, `W` | image rows and columns (`h`, `w` after ground sampling) |
  | `N` | pixels, flattened |
  | `M` | observations or residuals, flattened |
  | `S` | samples (draws, ensemble members) |
  | `time` | time steps or scenes |
  | `K` | clusters |
  | `r` | rank of a low-rank factor |
  | `k` | side of a convolution kernel |

### The public API

- Export a public name from the `__all__` of the module that defines it and
  of its subpackage's `__init__.py`: that is its public home
  (`radtrax.retrieval.absorption.fit_transmittance`,
  `radtrax.retrieval.band_table.BandTable`). Re-export it from
  `src/radtrax/__init__.py` (import and `__all__`) only if it is a headline
  name, which today means the exceptions, `ForwardModel` and
  `unit_absorption_target`; widening the root is a design decision, not a
  per-PR default. Every `__all__` stays sorted (ruff's `RUF022` and
  `test_all_is_sorted_and_unique` agree on the order).
- A new top-level module declares a sorted `__all__`, joins `SUBMODULES` in
  `tests/test_public_api.py`, and gets its own page in `docs/api/` (a
  `::: radtrax.<module>` block), a `nav` entry in `mkdocs.yml` and a row in
  `docs/api/index.md`.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the name at its public home (the top-level name
  when the root re-exports it), see "Documentation".

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's
docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of modules and `SUBPACKAGES` the set of subpackages; each declares a docstring and a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `lint-imports` (`uv run poe lint`, `lint.yml`) | radtrax never imports plumax |
| `scripts/check_base_install.py` (`environments.yml`) | Gate P5: a fresh `uv pip install .` holds no georeader, geotoolz or plumax, and every radtrax module imports without the extras |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `tests/conftest.py` | Float64 is on for the whole suite |
| `--doctest-modules` on `src/radtrax` (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `tests/test_exceptions.py` | The hierarchy: every error is a `RadtraxError` |
| `tests/test_gradcheck.py` | The gradient-check harness rejects a 1 % wrong derivative, including on an entry 1e-4 of the Jacobian's scale, and accepts correct ones |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `[tool.coverage.report] fail_under = 88` | Coverage of `src/radtrax` in the unit tier in CI, and in `uv run poe test-cov` |
| `strict_markers = true` | Only the registered tier markers (`slow`, `integration`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/radtrax` and `scripts` |

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in
`.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any
agent can read and follow them), and two read-only review checklists in
`.claude/agents/`:

| Job | Recipe |
|---|---|
| Add or update a guide page (MyST prose) | `add-guide-page` |
| Add or update an example notebook | `add-notebook` |
| Add an opacity provider (`OpacityProvider`) | `add-opacity-provider` |
| Add a solver (`RTSolver`) | `add-solver` |
| Add a surface (`Surface`) | `add-surface` |
| Add an instrument (`Instrument`) | `add-instrument` |
| Add a noise model (`NoiseModel`) | `add-noise-model` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `radtrax-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `numerics-reviewer.md`) |
| Write a squash commit message | `squash-commit` |
| Open or link GitHub issues | `report` (write the body), `gh-issue` (file it), `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `uv run poe gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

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
uv run poe test-all             # every tier
uv run poe test-cov             # every test with coverage and the 88 % gate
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

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). The markers are registered in `pyproject.toml` (`strict_markers = true`).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository. None here yet.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. `environments.yml` installs radtrax without extras and checks gate P5. A failure on main files an issue labelled `ci-failure`. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Tests that assert on random draws

radtrax draws no random numbers yet. When it does, randomness comes from a
`jax.random` key the caller passes; nothing seeds a global state.

- **Incidental randomness** (any draw would do): seed it
  (`jax.random.key(0)`, `numpy.random.default_rng(0)`) so a
  failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical
  property): bound the statistic by its own sampling distribution (a number
  of standard errors, a test's p-value floor), not by a tolerance tuned on
  one draw, and say in a comment where the bound comes from.

### Before every commit

All of these must pass, from the repo root:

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

## Coding principles

1. **Think before coding.** State assumptions; if a request has several
   readings, name them instead of picking one silently; if something is
   unclear, stop and ask; push back when a simpler approach exists.
2. **Simplicity first.** The minimum code that solves the problem: no
   speculative features, no single-use abstractions, no configurability
   nobody asked for, no error handling for impossible cases.
3. **Surgical changes.** Touch only what the task needs; match the existing
   style; don't refactor or add docstrings to code you didn't change;
   remove only what your change made unused, and mention (don't delete)
   unrelated dead code.
4. **Goal-driven.** Turn the task into a check (a failing test, a
   reproduced bug, a closed form to match) and loop until it passes; for
   multi-step work, state the plan with a check per step.

Also: Python 3.12+, `from __future__ import annotations` in every module,
type hints on every public function, `X | None` over `Optional`, specific
exceptions with `raise … from …`, Google-style docstrings, pure functions
with side effects isolated and explicit. When you suggest a change, propose
the code; when you fix a bug or add a feature, add the test that checks it.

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

### Pull Request Review Comments

After fixing a review comment, resolve its thread. Don't resolve threads you
didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

When the `gh` CLI is unavailable, use the GitHub MCP tools for the same
operations.

## Documentation

The docs are built by **two tools** and deployed as one site
(`docs/README.md` has the rationale); `docs.yml` builds them on every PR and
push to `main`, and `pages.yml` deploys `public/` to GitHub Pages from
`main`.

| Half | Tool | Source | Deployed at |
|---|---|---|---|
| Prose — home, guides, example notebooks | mystmd | `docs/*.md`, `docs/guide/`, `docs/notebooks/` (toc in `docs/myst.yml`) | `/` |
| API reference | Zensical + mkdocstrings | `docs/api/` (`docs_dir` in `mkdocs.yml`) | `/reference/` |

`uv run poe docs` runs `scripts/build_docs.py`: it builds the API with
`zensical build --strict`, serves `site/` on port 8910 so mystmd can read its
`objects.inv` (mystmd loads inventories only over http), runs
`myst build --html --strict`, rewrites the localhost API URLs to
`/reference/`, repairs anchors lowercased by mystmd's `$`-expansion bug, and
fails if any internal link in the assembled `public/` site does not resolve.
mystmd is a Node CLI (`npm install -g mystmd`), not a uv dependency; if its
theme download is blocked, `docs/README.md` says how to build against a local
clone of the theme.

- **Prose is MyST Markdown**, not MkDocs-Material syntax: `:::{note}`,
  `:::{tab-set}`, `:::{dropdown}` directives, not `!!!` / `===` / `???`.
- **Link to the API** with the `xref:` protocol and the **top-level**
  exported name: ``[`RadtraxError`](xref:api#radtrax.RadtraxError)``, not
  `radtrax.exceptions.RadtraxError` (mystmd lowercases `$`-abbreviated anchors;
  see `docs/README.md`). A name the root does not re-export links at its
  public home: ``[`d_norm`](xref:api#radtrax.retrieval.absorption.d_norm)``.
  A missing target fails `myst build --strict`.
- **URLs are flat**: a page's URL is its basename, with `_` turned into `-`
  (`guide/quickstart.md` → `/quickstart/`,
  `notebooks/smoothing_deep_dive.ipynb` → `/smoothing-deep-dive/`), so keep
  basenames unique across `docs/`, `docs/guide/` and `docs/notebooks/`;
  frontmatter `slug:` is ignored.
- **Site-nav URLs stay absolute** (`site.nav` in `docs/myst.yml`):
  the theme prefixes root-relative ones with `BASE_URL` a second time
  (`tests/test_build_docs.py` checks it).
- **API pages** (`docs/api/*.md`) are Zensical pages: prose plus `:::` blocks,
  `!!!` admonitions, listed in the `nav` of `mkdocs.yml`; docstrings are
  Google style (`docstring_style: google`), maths through MathJax
  (`pymdownx.arithmatex`).
- **Notebooks** in `docs/notebooks/` are committed as executed `.ipynb`
  files, authored as jupytext percent `.py` and deleted after conversion;
  mystmd renders the stored outputs without re-executing, so each must be
  listed in the `docs/myst.yml` toc. Figures render inline with
  `plt.show()`: no `savefig`, no committed PNGs. `notebooks/` at the root
  holds scratch notebooks, outside the docs. Full standards:
  `.github/instructions/docs-examples.instructions.md`.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues. Draft a whole wave of issues from
`docs/templates/wave-backlog.md` (see `docs/contributing.md`).
