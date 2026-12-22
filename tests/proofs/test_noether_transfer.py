"""Proofs about Beer–Lambert radiances and the matched filter's target.

They hold for every value of the numbers, on 1 or 2 layers and 1 or 2 wavelengths.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from radtrax import ForwardModel, unit_absorption_target
from radtrax.atmosphere import (
    AVOGADRO_PER_MOL,
    CM2_PER_M2,
    AtmosphericState,
    ViewingGeometry,
)
from radtrax.instrument import Instrument
from radtrax.optics import OpticalProperties
from radtrax.solvers import BeerLambert
from radtrax.spectroscopy import OpacityProvider
from radtrax.surface import Lambertian

from ._scalars import claim


COSINES = {"mu0": (0.0, 1.0), "mu": (0.0, 1.0)}


def _radiance(tau: list[Any], mu0: Any, mu: Any, albedo: Any) -> Any:
    """The radiance at one wavelength under layers of optical depths ``tau``."""
    optics = OpticalProperties(jnp.ones(1), jnp.stack(tau)[:, None])
    solver = BeerLambert(1.0)
    return solver(optics, Lambertian(albedo), ViewingGeometry(mu0, mu))[0]


class _Opacity(OpacityProvider):
    """τ = σ × gas column, for any cross-section σ of each layer and wavelength."""

    nu_cm: Any
    sigma: Any

    def __call__(self, state: AtmosphericState) -> Any:
        return self.sigma * (state.air_column() * state.vmr["CH4"])[:, None]


class _Bands(Instrument):
    """Band values = weights × radiance."""

    nu_cm: Any
    weights: Any

    def __call__(self, radiance: Any) -> Any:
        return self.weights @ radiance


def _model(sigma: Any, weights: Any) -> ForwardModel:
    """A forward model with any cross-sections and any one band."""
    nu = jnp.arange(1.0, sigma.shape[1] + 1)
    return ForwardModel(_Opacity(nu, sigma), BeerLambert(1.0), _Bands(nu, weights))


def _state(vmr: Any, p: Any) -> AtmosphericState:
    """Two layers of 1 km at one temperature, with any mixing ratios.

    Pass a symbolic pressure to prove an identity: with numbers, JAX folds the
    air columns, and the identity is off by their rounding.
    """
    return AtmosphericState(
        p_pa=p,
        t_k=jnp.full(2, 280.0),
        z_m=jnp.array([500.0, 1500.0]),
        dz_m=jnp.array([1000.0, 1000.0]),
        vmr={"CH4": vmr},
    )


@claim("mu0", "mu", "albedo", within=COSINES)
def clear_air_shows_the_surface(mu0: Any, mu: Any, albedo: Any) -> Any:
    """With no absorber the radiance is E₀ μ₀ A / π."""
    zero = jnp.zeros(())
    return _radiance([zero, zero], mu0, mu, albedo) - mu0 / jnp.pi * albedo


@claim("t0", "t1", "mu0", "mu", "albedo", within=COSINES)
def layers_act_as_their_sum(t0: Any, t1: Any, mu0: Any, mu: Any, albedo: Any) -> Any:
    """Two layers of a flat atmosphere absorb as one with their total depth."""
    whole = _radiance([t0 + t1], mu0, mu, albedo)
    return _radiance([t0, t1], mu0, mu, albedo) - whole


@claim("t0", "t1", "mu0", "mu", "albedo", within=COSINES)
def sun_and_sensor_can_swap(t0: Any, t1: Any, mu0: Any, mu: Any, albedo: Any) -> Any:
    """Radiance over the cosine of the Sun is the same with the two swapped."""
    there = _radiance([t0, t1], mu0, mu, albedo) / mu0
    return there - _radiance([t0, t1], mu, mu0, albedo) / mu


@claim("mu0", "mu", within=COSINES, false=True)
def radiances_swap_without_the_cosine(mu0: Any, mu: Any) -> Any:
    """The radiances themselves are not reciprocal."""
    clear = [jnp.zeros(())]
    return _radiance(clear, mu0, mu, 1.0) - _radiance(clear, mu, mu0, 1.0)


@claim(
    "t0",
    "t1",
    "mu0",
    "mu",
    "albedo",
    positive=("t0", "t1", "albedo"),
    within=COSINES,
    never_positive=True,
)
def absorption_never_brightens(t0: Any, t1: Any, mu0: Any, mu: Any, albedo: Any) -> Any:
    """More optical depth never gives more radiance."""
    return _radiance([t0 + t1], mu0, mu, albedo) - _radiance([t0], mu0, mu, albedo)


@claim("t", false=True)
def absorption_is_linear(t: Any) -> Any:
    """Radiance is not 1 − mτ: absorption saturates."""
    lost = _radiance([t], 1.0, 1.0, 1.0) * jnp.pi
    return lost - (1.0 - 2.0 * t)


@claim(
    "mu0",
    "mu",
    "albedo",
    shapes={"sigma": (2, 1), "vmr": (2,), "profile": (2,), "p": (2,)},
    positive=("albedo", "profile0", "profile1", "p0", "p1"),
    within=COSINES,
)
def target_is_the_mean_cross_section(
    mu0: Any, mu: Any, albedo: Any, sigma: Any, vmr: Any, profile: Any, p: Any
) -> Any:
    """At one wavelength the target is −m Σ wₗσₗ / Σ wₗ, per mol/m², for a profile w.

    So it depends neither on the surface nor on the methane already there.
    """
    target = unit_absorption_target(
        _model(sigma, jnp.ones((1, 1))),
        _state(vmr, p),
        Lambertian(albedo),
        ViewingGeometry(mu0, mu),
        profile=profile,
    )[0]
    mean = (sigma[:, 0] @ profile) / jnp.sum(profile)
    per_mole = AVOGADRO_PER_MOL / CM2_PER_M2
    return target + (1.0 / mu0 + 1.0 / mu) * mean * per_mole


@claim(
    "delta",
    "mu0",
    "mu",
    "albedo",
    shapes={"sigma": (2, 1), "vmr": (2,), "p": (2,)},
    positive=("albedo", "p0", "p1"),
    within=COSINES,
)
def one_wavelength_decays_with_its_target(
    delta: Any, mu0: Any, mu: Any, albedo: Any, sigma: Any, vmr: Any, p: Any
) -> Any:
    """At one wavelength a plume multiplies the radiance by exp(ΔX · target)."""
    model, state = _model(sigma, jnp.ones((1, 1))), _state(vmr, p)
    scene = (Lambertian(albedo), ViewingGeometry(mu0, mu))
    plume = model(state.add_column("CH4", delta), *scene)[0]
    target = unit_absorption_target(model, state, *scene)[0]
    return plume - model(state, *scene)[0] * jnp.exp(target * delta)


@claim("delta", positive=("delta",), false=True)
def bands_decay_with_their_target(delta: Any) -> Any:
    """A band of two wavelengths does not: the strong one saturates first."""
    sigma = jnp.array([[0.0, 1e-20], [0.0, 1e-20]])
    state = _state(jnp.zeros(2), jnp.array([95000.0, 85000.0]))
    model = _model(sigma, jnp.ones((1, 2)))
    scene = (Lambertian(1.0), ViewingGeometry(1.0, 1.0))
    plume = model(state.add_column("CH4", delta), *scene)[0]
    target = unit_absorption_target(model, state, *scene)[0]
    return plume - model(state, *scene)[0] * jnp.exp(target * delta)


@claim(
    "mu0",
    "mu",
    "albedo",
    shapes={"sigma": (2, 2), "weights": (1, 2), "vmr": (2,), "p": (2,)},
    positive=("albedo", "sigma0", "sigma1", "weights0", "weights1", "p0", "p1"),
    within=COSINES,
    never_positive=True,
    # cross-sections in cm², small enough that some light is left
    example={
        **dict.fromkeys(("mu0", "mu", "albedo", "weights0", "weights1"), 1.0),
        **dict.fromkeys(("sigma0", "sigma1", "sigma2", "sigma3"), 1e-21),
        **dict.fromkeys(("vmr0", "vmr1"), 2e-6),
        **dict.fromkeys(("p0", "p1"), 90000.0),
    },
)
def target_is_never_positive(
    mu0: Any, mu: Any, albedo: Any, sigma: Any, weights: Any, vmr: Any, p: Any
) -> Any:
    """An absorber never brightens a band whose response is positive."""
    model, geometry = _model(sigma, weights), ViewingGeometry(mu0, mu)
    return unit_absorption_target(model, _state(vmr, p), Lambertian(albedo), geometry)[
        0
    ]
