"""Proofs about the sensor's pixels, on scenes of 3 x 2 or 2 x 4 fine pixels.

A coarse pixel is 2 x 2 of them.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from radtrax.instrument import GroundSamplingDistance

from ._scalars import claim


BLOCKS = GroundSamplingDistance(2)


@claim(shapes={"x": (3, 2, 1), "y": (1, 1, 1)})
def sampling_adjoint_is_the_transpose(x: Any, y: Any) -> Any:
    """⟨S x, y⟩ = ⟨x, Sᵀy⟩, with a row that no whole pixel covers."""
    return jnp.sum(BLOCKS.apply(x) * y) - jnp.sum(x * BLOCKS.adjoint(y, (3, 2, 1)))


@claim(shapes={"x": (2, 4, 1)})
def sampling_keeps_the_mean(x: Any) -> Any:
    """Coarse pixels have the mean radiance of the fine ones they cover."""
    return jnp.mean(BLOCKS.apply(x)) - jnp.mean(x)


@claim(shapes={"y": (1, 2, 1), "u": (1, 2, 1)})
def sampling_its_adjoint_divides_by_the_block(y: Any, u: Any) -> Any:
    """S Sᵀ = I / f², so the adjoint is not the inverse."""
    return jnp.sum(u * (BLOCKS.apply(BLOCKS.adjoint(y, (2, 4, 1))) - y / 4.0))


@claim(shapes={"x": (3, 2, 1)}, false=True)
def sampling_keeps_the_mean_of_a_crop(x: Any) -> Any:
    """With a row left over the mean changes."""
    return jnp.mean(BLOCKS.apply(x)) - jnp.mean(x)
