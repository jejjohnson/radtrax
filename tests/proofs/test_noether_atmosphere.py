"""Proofs about the layered atmosphere: columns, hydrostatic layers, slant paths.

They hold for every value of the numbers, on 2 layers between 3 levels.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether
from geophysix.constants import STANDARD

from radtrax.atmosphere import (
    AVOGADRO_PER_MOL,
    CM2_PER_M2,
    STANDARD_GRAVITY_M_PER_S2,
    AtmosphericState,
    ViewingGeometry,
    layers_from_levels,
)

from ._scalars import claim


#: 0.1 % apart, so that no layer is on the series that replaces log(p₀ / p₁)
LEVELS = (
    lambda p0, p1: noether.gt(p0, 1.001 * p1),
    lambda p1, p2: noether.gt(p1, 1.001 * p2),
)


def _state(p: Any, t: Any, dz: Any, vmr: Any) -> AtmosphericState:
    return AtmosphericState(
        p_pa=p, t_k=t, z_m=jnp.zeros_like(dz), dz_m=dz, vmr={"CH4": vmr}
    )


@claim(
    "delta",
    shapes={"p": (2,), "t": (2,), "dz": (2,), "vmr": (2,), "profile": (2,)},
    positive=("p0", "p1", "t0", "t1", "dz0", "dz1", "profile0", "profile1"),
)
def a_plume_adds_its_column(
    delta: Any, p: Any, t: Any, dz: Any, vmr: Any, profile: Any
) -> Any:
    """`add_column` adds ΔX to the gas column, whatever the profile's scale."""
    state = _state(p, t, dz, vmr)
    more = state.add_column("CH4", delta, profile).column("CH4") - state.column("CH4")
    return more * CM2_PER_M2 / AVOGADRO_PER_MOL - delta


@claim(
    "delta",
    shapes={"p": (2,), "t": (2,), "dz": (2,), "vmr": (2,)},
    positive=("p0", "p1", "t0", "t1", "dz0", "dz1"),
)
def a_plume_starts_at_the_ground(delta: Any, p: Any, t: Any, dz: Any, vmr: Any) -> Any:
    """Without a profile the whole column goes in the bottom layer."""
    more = _state(p, t, dz, vmr).add_column("CH4", delta)
    return more.vmr["CH4"][1] - vmr[1]


@claim("delta", positive=("delta",), false=True)
def a_plume_raises_every_layer_alike(delta: Any) -> Any:
    """Equal shares of a column are not equal mixing ratios: thin air changes more."""
    state = _state(
        jnp.array([90000.0, 45000.0]), jnp.full(2, 280.0), jnp.ones(2), jnp.zeros(2)
    )
    vmr = state.add_column("CH4", delta, jnp.ones(2)).vmr["CH4"]
    return (vmr[0] - vmr[1]) * 1e6


@claim(
    shapes={"p": (3,), "t": (3,)},
    positive=("p0", "p1", "p2", "t0", "t1", "t2"),
    given=LEVELS,
)
def each_layer_weighs_its_pressure_drop(p: Any, t: Any) -> Any:
    """ρ g dz = p₀ − p₁ in the bottom layer, with ρ from its mean p and T."""
    state = layers_from_levels(p, t, {})
    density = state.p_pa[0] / (STANDARD.dry_air_gas_constant * state.t_k[0])
    return density * STANDARD_GRAVITY_M_PER_S2 * state.dz_m[0] - (p[0] - p[1])


@claim("p", positive=("p",), false=True)
def the_plain_mean_pressure_weighs_it_too(p: Any) -> Any:
    """The arithmetic mean of the levels' pressures does not close the balance."""
    levels = jnp.stack([2.0 * p, p])
    state = layers_from_levels(levels, jnp.full(2, 280.0), {})
    density = 1.5 * p / (STANDARD.dry_air_gas_constant * state.t_k[0])
    return density * STANDARD_GRAVITY_M_PER_S2 * state.dz_m[0] / p - 1.0


@claim(
    "ground",
    shapes={"p": (3,), "t": (3,)},
    positive=("p0", "p1", "p2", "t0", "t1", "t2"),
    given=LEVELS,
)
def layers_leave_no_gap(ground: Any, p: Any, t: Any) -> Any:
    """The top of the bottom layer is the bottom of the next one."""
    state = layers_from_levels(p, t, {}, z_surface_m=ground)
    top = state.z_m[0] + state.dz_m[0] / 2
    return top - (state.z_m[1] - state.dz_m[1] / 2)


@claim(
    "mu0",
    "mu",
    "z",
    "dz",
    "radius",
    positive=("dz", "radius"),
    within={"mu0": (0.0, 1.0), "mu": (0.0, 1.0)},
    given=(lambda z, dz: noether.gt(z, dz / 2),),
    never_positive=True,
)
def a_round_earth_shortens_the_path(
    mu0: Any, mu: Any, z: Any, dz: Any, radius: Any
) -> Any:
    """A layer above the ground has at most the flat atmosphere's air mass."""
    geometry = ViewingGeometry(mu0, mu)
    layer = geometry.layer_air_mass(z[None], dz[None], earth_radius_m=radius)[0]
    return layer - geometry.air_mass()


@claim("z", positive=("z",), false=True)
def a_round_earth_has_the_flat_air_mass(z: Any) -> Any:
    """Away from nadir the two differ, and more so higher up."""
    geometry = ViewingGeometry(0.5, 0.5)
    layer = geometry.layer_air_mass(z[None], z[None])[0]
    return layer - geometry.air_mass()
