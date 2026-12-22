"""Proofs about the matched filter and the running background, on 2 or 3 bands.

The covariance is diagonal, with any positive variances. The moments are those of
4 samples on 2 bands, merged from batches of 3 and 1.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import jax.numpy as jnp
import lineax as lx
import noether

from radtrax.retrieval.matched_filter import (
    WelfordAccumulator,
    apply_adaptive_mf,
    apply_pixel,
    score_sensitivity,
    score_std,
    streaming,
)

from ._scalars import claim


BANDS = {"mean": (3,), "variance": (3,), "target": (3,)}
VARIANCE = ("variance0", "variance1", "variance2")
#: the gas absorbs in the first band; the others may be anything
ABSORBS = (lambda target0: noether.lt(target0, 0.0),)


@claim("amount", shapes=BANDS, positive=VARIANCE, given=ABSORBS)
def score_of_a_plume_is_its_amount(
    amount: Any, mean: Any, variance: Any, target: Any
) -> Any:
    """The background plus α times the target scores α, without bias."""
    cov = lx.DiagonalLinearOperator(variance)
    return apply_pixel(mean + amount * target, mean, cov, target) - amount


@claim(
    "scale",
    shapes=BANDS | {"pixel": (3,)},
    positive=("scale", *VARIANCE),
    given=ABSORBS,
)
def score_ignores_the_noise_level(
    scale: Any, mean: Any, variance: Any, target: Any, pixel: Any
) -> Any:
    """Scaling the whole covariance leaves the score alone."""
    before = apply_pixel(pixel, mean, lx.DiagonalLinearOperator(variance), target)
    louder = lx.DiagonalLinearOperator(scale * variance)
    return apply_pixel(pixel, mean, louder, target) - before


@claim("scale", positive=("scale",), false=True)
def score_ignores_the_noise_of_one_band(scale: Any) -> Any:
    """Scaling one band's variance changes it."""
    cov = lx.DiagonalLinearOperator(jnp.stack([scale, jnp.ones(())]))
    pixel = jnp.array([1.0, 0.0])
    return apply_pixel(pixel, jnp.zeros(2), cov, jnp.ones(2)) - 0.5


@claim(shapes=BANDS | {"pixel": (3,)}, positive=VARIANCE, given=ABSORBS)
def adaptive_filter_is_the_same_filter(
    mean: Any, variance: Any, target: Any, pixel: Any
) -> Any:
    """With one background for all, the per-pixel filter gives the same score."""
    cube, means, variances = (a[None, None] for a in (pixel, mean, variance))
    score = apply_adaptive_mf(cube, means, variances, target)[0, 0]
    cov = lx.DiagonalLinearOperator(variance)
    return score - apply_pixel(pixel, mean, cov, target)


@claim(
    shapes={"weights": (2,), "variance": (2,), "target": (2,)},
    positive=("variance0", "variance1"),
    given=ABSORBS,
    never_positive=True,
)
def no_linear_filter_is_quieter(weights: Any, variance: Any, target: Any) -> Any:
    """A wᵀ(x − μ) that also scores α for α t has at least the filter's variance.

    Unit gain is wᵀt = 1; both sides are multiplied by (wᵀt)² instead.
    """
    noise = score_std(lx.DiagonalLinearOperator(variance), target)
    gain = weights @ target
    return noise**2 * gain**2 - weights @ (variance * weights)


@claim(shapes={"mean": (3,), "variance": (3,), "a": (3,)}, positive=VARIANCE)
def true_target_has_sensitivity_one(mean: Any, variance: Any, a: Any) -> Any:
    """With t = μ a, the pixel's own response, a small plume scores its amount."""
    cov = lx.DiagonalLinearOperator(variance)
    return score_sensitivity(mean, cov, mean * a, a) - 1.0


def _summary(samples: Any) -> WelfordAccumulator:
    """The accumulator of a batch, from the definitions of its moments."""
    count, bands = samples.shape
    summary = WelfordAccumulator(n_bands=bands)
    centred = samples - jnp.mean(samples, axis=0)
    squares = jnp.sum(centred**2, axis=1)
    summary.count = count
    summary._mean = jnp.mean(samples, axis=0)
    summary._M2 = centred.T @ centred
    summary._M3 = squares @ centred
    summary._M4 = squares @ squares
    return summary


def _merged(samples: Any) -> WelfordAccumulator:
    """The same from its first 3 samples and its last, merged.

    With 4 samples the weight 1/4 is exact; 1/3 is a rounded number, for which
    the claims would be false.
    """
    first, rest = _summary(samples[:3]), _summary(samples[3:])
    with (
        mock.patch.object(streaming, "np", jnp),
        mock.patch.object(streaming, "float", lambda x: x, create=True),
    ):
        return first.merge(rest)


@claim(shapes={"x": (4, 2), "u": (2,)})
def merged_batches_have_the_covariance(x: Any, u: Any) -> Any:
    """Merging two batches gives the co-moment of all their samples, along any u."""
    return u @ (_merged(x)._M2 - _summary(x)._M2) @ u


@claim(shapes={"x": (4, 2), "u": (2,)})
def merged_batches_have_the_third_moment(x: Any, u: Any) -> Any:
    """And the third moment that the next merge needs."""
    return u @ (_merged(x)._M3 - _summary(x)._M3)


@claim(shapes={"x": (4, 2)})
def merged_batches_have_the_fourth_moment(x: Any) -> Any:
    """And the fourth moment that sets the shrinkage."""
    return _merged(x)._M4 - _summary(x)._M4


@claim("x", "y", false=True)
def batches_add_without_their_means(x: Any, y: Any) -> Any:
    """The co-moments of two batches do not just add: their means differ."""
    samples = jnp.stack([x, x, x, y])[:, None]
    parts = _summary(samples[:3])._M2 + _summary(samples[3:])._M2
    return (_merged(samples)._M2 - parts)[0, 0]
