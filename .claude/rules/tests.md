---
paths:
  - "tests/**"
  - "lean/**"
---

# Tests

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
| `tests/proofs/` (tier `proof`) | Lean proofs, by [noether](https://github.com/pmocz/noether): the two-way transmission, its reciprocity and the unit absorption target; the layers' columns, hydrostatic thickness and slant path; the Legendre albedo's end values and mean; the slab's Beer–Lambert and Maclaurin forms; the matched filter's gain and its optimality; the band-ratio retrievals' invariances; the 3D-Var cost and gradient in whitened variables; the pixel sampling and its adjoint; the merge of batch moments |
| `[tool.coverage.report] fail_under = 88` | Coverage of `src/radtrax` in the unit tier in CI, and in `uv run poe test-cov` |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`, `proof`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo), format, types on `src/radtrax` and `scripts` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). The markers are registered in `pyproject.toml` (`strict_markers = true`).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository. None here yet.
- **`proof`:** a claim in `tests/proofs/`, proved in Lean. The folder's `conftest.py` sets the marker. See "Proofs" below.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python; the proofs on one |

Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. `environments.yml` installs radtrax without extras and checks gate P5. A failure on main files an issue labelled `ci-failure`. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

### Proofs

A proof holds for every value of its arguments for which each division, logarithm and root in it is defined, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding or underflow: keep the numerical test of the same property.

- `claim` in `tests/proofs/_scalars.py` proves a claim about numbers, or about arrays at the sizes that its `shapes` give (1 to 4 of each: layers, wavelengths, bands, pixels or samples). It says nothing about other sizes, so keep them small and say them in the module's docstring.
- The claim traces the library's own function, with a few JAX functions written out because noether 0.3.1 lacks them: `log1p`, `lax.scan`, `jacfwd`, and the primitives in `_MORE_PRIMITIVES`. `eqx.error_if` is dropped: assume what it checks.
- Keep pressures and other inputs symbolic. JAX folds numbers into rounded constants, and an identity that holds up to rounding is false for Lean. Where a size gives a fraction such as 1/3, choose one that gives an exact one.
- Not proved: the point-spread convolution (noether has no convolution) and the third-order Maclaurin slope (its 1/6 is rounded).
- Beside each group of claims, put one that is false and must fail (`false=True`). It passes whenever Lean cannot prove it, so check with numbers that it is false.
- On a pull request, CI compares each claim's Lean statement before and after the change, which needs no Lean, and proves only the claims that differ. `uv run poe test-proofs --since origin/main` does the same locally.
- `uv run poe test-proofs` needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes. `uv run poe install` installs noether, so a bare `pytest` then collects the claims too; add `--ignore=tests/proofs` to leave them out.
- When Lean cannot finish a proof alone, noether writes a stub to `lean/Noether/Proofs/`: finish it there and commit it. The `stmt-hash` ties a proof to its statement: when the function changes, the proof fails as stale, so run the proofs again, copy the new statement and hash over, and repair it. Delete the stub of a claim that turned out false.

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
