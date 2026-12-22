---
paths:
  - "src/**"
  - "scripts/**"
---

# Code

## Module map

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

## Python

Python 3.12+, `from __future__ import annotations` in every module,
type hints on every public function, `X | None` over `Optional`, specific
exceptions with `raise … from …`, Google-style docstrings, pure functions
with side effects isolated and explicit.
