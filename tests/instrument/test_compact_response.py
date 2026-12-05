"""BandInstrument through radiomax's compact response (radtrax#343)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from radtrax.exceptions import ParameterError
from radtrax.instrument import BandInstrument, SpectralResponseFunction


# 10⁴ nodes over 2000–2500 nm and 30 Gaussian bands of 8.5 nm, EMIT-like.
NU = np.arange(4000.0, 5000.0, 0.1)
SHIFTS = [0.0, 0.37]


@pytest.fixture(scope="module")
def srf() -> SpectralResponseFunction:
    centres = np.linspace(2020.0, 2480.0, 30)
    return SpectralResponseFunction(
        wavelengths_hr_nm=1e7 / NU[::-1],
        band_centers_nm=centres,
        band_widths_nm=np.full(centres.size, 8.5),
        band_names=tuple(f"B{b}" for b in range(centres.size)),
    )


def _radiance() -> jax.Array:
    """A spectrum with structure inside every band                    (G,)."""
    return jnp.asarray(1.0 + 0.3 * np.sin(NU / 3.0) + 0.1 * np.cos(NU / 0.7))


@pytest.mark.parametrize("shift_cm", SHIFTS)
def test_compact_at_threshold_zero_matches_dense(
    srf: SpectralResponseFunction, shift_cm: float
) -> None:
    dense = BandInstrument.from_srf(srf, NU, shift_cm=shift_cm, compact=False)
    compact = BandInstrument.from_srf(
        srf, NU, shift_cm=shift_cm, compact=True, threshold=0.0
    )
    assert dense.compact is None and compact.compact is not None
    # built on demand from the compact form, which renormalises each row; XLA
    # flushes the subnormal tail weights to zero
    np.testing.assert_allclose(
        compact.response, dense.response, rtol=1e-12, atol=1e-300
    )
    radiance = _radiance()
    expected = dense(radiance)
    np.testing.assert_allclose(compact(radiance), expected, rtol=1e-12, atol=0)
    jitted = eqx.filter_jit(lambda inst, x: inst(x))(compact, radiance)
    np.testing.assert_allclose(jitted, expected, rtol=1e-12, atol=0)


def test_the_rule_keeps_compact_only_when_it_pays(
    srf: SpectralResponseFunction,
) -> None:
    # At τ = 0 a Gaussian reaches ~38σ before it underflows: half the grid.
    assert BandInstrument.from_srf(srf, NU, threshold=0.0).compact is None
    # At the default τ = 1e-6 it keeps ~5σ each side.
    compact = BandInstrument.from_srf(srf, NU).compact
    assert compact is not None
    assert compact.weights.shape[1] < NU.size / 4


def test_a_compact_instrument_stores_no_dense_matrix(
    srf: SpectralResponseFunction,
) -> None:
    instrument = BandInstrument.from_srf(srf, NU)
    n_bands = srf.n_bands
    assert instrument.compact is not None and instrument.n_bands == n_bands
    for leaf in jax.tree_util.tree_leaves(instrument):
        assert np.size(leaf) < n_bands * NU.size / 2
    assert instrument.response.shape == (n_bands, NU.size)  # built on demand


def test_per_um_stays_dense(srf: SpectralResponseFunction) -> None:
    # Its rows sum to the band's ν²/10⁴, which the compact form would renormalise.
    assert BandInstrument.from_srf(srf, NU, per_um=True, threshold=0.1).compact is None
    with pytest.raises(ParameterError, match="per_um"):
        BandInstrument.from_srf(srf, NU, per_um=True, compact=True)


@pytest.mark.parametrize("threshold", [1e-6, 1e-2, 0.2])
def test_a_threshold_moves_each_band_within_its_dropped_share(
    srf: SpectralResponseFunction, threshold: float
) -> None:
    """|y_τ − y| ≤ ε_b (max L − min L), ε_b the share of band b below τ max."""
    dense = BandInstrument.from_srf(srf, NU, compact=False)
    compact = BandInstrument.from_srf(srf, NU, threshold=threshold, compact=True)
    response = np.asarray(dense.response)
    dropped = np.where(
        response > threshold * response.max(axis=1, keepdims=True), 0.0, response
    ).sum(axis=1)
    radiance = _radiance()
    spread = float(radiance.max() - radiance.min())
    error = np.abs(np.asarray(compact(radiance) - dense(radiance)))
    assert np.all(error <= dropped * spread + 1e-12)
    assert np.any(error > 0.0)


@pytest.mark.parametrize("mode", [False, True])
@pytest.mark.parametrize("shift_cm", SHIFTS)
def test_the_adjoint_passes_the_dot_product_test(
    srf: SpectralResponseFunction, mode: bool, shift_cm: float
) -> None:
    """⟨I(L), y⟩ = ⟨L, I*(y)⟩, through the compact form and the dense one."""
    instrument = BandInstrument.from_srf(
        srf, NU, shift_cm=shift_cm, compact=mode, threshold=1e-6
    )
    rng = np.random.default_rng(0)
    radiance = jnp.asarray(rng.standard_normal(NU.size))
    bands = jnp.asarray(rng.standard_normal(instrument.n_bands))
    lhs = float(instrument(radiance) @ bands)
    rhs = float(radiance @ instrument.adjoint(bands))
    assert rhs == pytest.approx(lhs, rel=1e-12)
    # and it is the reverse-mode derivative of the call
    _, vjp = jax.vjp(instrument, radiance)
    np.testing.assert_allclose(
        instrument.adjoint(bands), vjp(bands)[0], rtol=1e-12, atol=1e-15
    )


def test_the_shift_gradient_matches_the_dense_one(
    srf: SpectralResponseFunction,
) -> None:
    radiance = _radiance()

    def total(instrument: BandInstrument, shift: jax.Array) -> jax.Array:
        moved = eqx.tree_at(lambda inst: inst.shift_cm, instrument, shift)
        return jnp.sum(moved(radiance))

    dense = BandInstrument.from_srf(srf, NU, compact=False)
    compact = BandInstrument.from_srf(srf, NU, compact=True, threshold=0.0)
    shift = jnp.asarray(0.37)
    expected = jax.grad(total, argnums=1)(dense, shift)
    got = jax.grad(total, argnums=1)(compact, shift)
    np.testing.assert_allclose(got, expected, rtol=1e-12)


def test_a_compact_response_on_another_grid_is_rejected(
    srf: SpectralResponseFunction,
) -> None:
    compact = BandInstrument.from_srf(srf, NU, compact=True).compact
    assert compact is not None
    with pytest.raises(ValueError, match="response must be"):
        BandInstrument(NU[:-1], compact)


def test_the_observation_model_takes_a_compact_instrument(
    srf: SpectralResponseFunction,
) -> None:
    from radtrax.retrieval.var3d import RadianceObservationModel

    instrument = BandInstrument.from_srf(srf, NU)
    model = RadianceObservationModel(jnp.zeros(NU.size), instrument)
    assert model.n_bands == srf.n_bands
    with pytest.raises(ValueError, match="does not align"):
        RadianceObservationModel(jnp.zeros(NU.size - 1), instrument)


def test_the_compact_tables_are_fixed_under_filter_grad(
    srf: SpectralResponseFunction,
) -> None:
    """A gradient step moves no table, so the adjoint stays the transpose."""
    instrument = BandInstrument.from_srf(srf, NU, shift_cm=0.37)
    radiance = _radiance()
    grads = eqx.filter_grad(lambda inst: jnp.sum(inst(radiance) ** 2))(instrument)
    tables = grads.compact
    assert tables is not None
    for table in jax.tree_util.tree_leaves(tables):
        assert not np.any(np.asarray(table))
    assert float(grads.shift_cm) != 0.0
    # one gradient-descent step over every inexact leaf, as an optimiser takes
    params, static = eqx.partition(instrument, eqx.is_inexact_array)
    step = jax.tree.map(
        lambda p, g: p - 0.1 * g, params, eqx.filter(grads, eqx.is_inexact_array)
    )
    moved = eqx.combine(step, static)
    bands = jnp.asarray(np.random.default_rng(1).standard_normal(instrument.n_bands))
    lhs = float(moved(radiance) @ bands)
    assert float(radiance @ moved.adjoint(bands)) == pytest.approx(lhs, rel=1e-12)


def test_jax_grad_over_a_compact_instrument(srf: SpectralResponseFunction) -> None:
    # jax.grad takes every leaf, the index tables included (stored as floats)
    instrument = BandInstrument.from_srf(
        srf, NU, shift_cm=0.37, compact=True, threshold=0.0
    )
    dense = BandInstrument.from_srf(srf, NU, shift_cm=0.37, compact=False)
    radiance = _radiance()
    grads = jax.grad(lambda inst: jnp.sum(inst(radiance)))(instrument)
    expected = jax.grad(lambda inst: jnp.sum(inst(radiance)))(dense)
    np.testing.assert_allclose(grads.shift_cm, expected.shift_cm, rtol=1e-10)


def test_a_compact_response_cannot_be_replaced(srf: SpectralResponseFunction) -> None:
    instrument = BandInstrument.from_srf(srf, NU)
    with pytest.raises(ParameterError, match="derived"):
        eqx.tree_at(lambda inst: inst.response, instrument, jnp.zeros((30, NU.size)))
