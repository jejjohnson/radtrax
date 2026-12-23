"""Proofs about the spectral albedo, for any 3 Legendre coefficients."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import noether

from radtrax.surface import PolynomialAlbedo

from ._scalars import claim


WINDOW = (lambda lo, hi: noether.gt(hi, lo),)


def _albedo(c: Any, lo: Any, hi: Any, *nu: Any) -> Any:
    """The albedo with coefficients ``c`` on [lo, hi], at each ν."""
    return PolynomialAlbedo(c, jnp.stack([lo, hi])).albedo(jnp.stack(nu))


@claim("lo", "hi", shapes={"c": (3,)}, given=WINDOW)
def coefficients_add_at_the_end(lo: Any, hi: Any, c: Any) -> Any:
    """At the window's end every Legendre polynomial is 1."""
    return _albedo(c, lo, hi, hi)[0] - jnp.sum(c)


@claim("lo", "hi", shapes={"c": (3,)}, given=WINDOW)
def coefficients_alternate_at_the_start(lo: Any, hi: Any, c: Any) -> Any:
    """At its start they are ±1 in turn."""
    return _albedo(c, lo, hi, lo)[0] - (c[0] - c[1] + c[2])


@claim("lo", "hi", shapes={"c": (3,)}, given=WINDOW)
def first_coefficient_is_the_mean(lo: Any, hi: Any, c: Any) -> Any:
    """c₀ is the mean albedo of the window, by Simpson's rule (exact here)."""
    values = _albedo(c, lo, hi, lo, (lo + hi) / 2, hi)
    return (values[0] + 4.0 * values[1] + values[2]) / 6.0 - c[0]


@claim(shapes={"c": (3,)}, false=True)
def first_coefficient_is_the_middle(c: Any) -> Any:
    """c₀ is not the albedo at the middle: P₂(0) = −1/2."""
    return _albedo(c, jnp.zeros(()), jnp.ones(()), jnp.asarray(0.5))[0] - c[0]
