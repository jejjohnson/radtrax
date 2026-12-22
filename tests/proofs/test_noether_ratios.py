"""Proofs about the band-ratio signals of methane, on scenes of 2 pixels.

``eps`` guards the logarithms of dark pixels; it is 0 here, where every
reflectance is positive. A signal is proved on the first pixel: the order of the
pixels changes nothing.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from radtrax.retrieval import mbmp

from ._scalars import claim


SCENE = {"r11": (2,), "r12": (2,)}
PASSES = SCENE | {"ref11": (2,), "ref12": (2,)}


def _entries(*names: str) -> tuple[str, ...]:
    """The names of the 2 pixels of each band."""
    return tuple(f"{name}{i}" for name in names for i in range(2))


@claim(shapes={"x": (2,), "y": (2,)}, positive=_entries("x"))
def scale_factor_is_least_squares(x: Any, y: Any) -> Any:
    """What c x leaves of y is orthogonal to x, so no other factor fits better."""
    return jnp.sum(x * (y - mbmp.scale_factor(x, y) * x))


@claim("gain", shapes=PASSES, positive=("gain", *_entries(*PASSES)))
def mbmp_ignores_a_band_gain(
    gain: Any, r11: Any, r12: Any, ref11: Any, ref12: Any
) -> Any:
    """A calibration gain on band 12 of one pass leaves the signal alone."""
    before = mbmp.mbmp_signal(r11, r12, ref11, ref12, eps=0.0)[0]
    return mbmp.mbmp_signal(r11, gain * r12, ref11, ref12, eps=0.0)[0] - before


@claim("gain", shapes=SCENE, positive=("gain", *_entries(*SCENE)))
def mbsp_ignores_a_band_gain(gain: Any, r11: Any, r12: Any) -> Any:
    """So does the single-pass signal, whose scale factor absorbs it."""
    before = mbmp.mbsp_signal(r11, r12, eps=0.0)[0]
    return mbmp.mbsp_signal(r11, gain * r12, eps=0.0)[0] - before


@claim("gain", positive=("gain",), false=True)
def log_signal_ignores_a_band_gain(gain: Any) -> Any:
    """Without scale factors the gain shows up as methane."""
    return mbmp.mbmp_log_signal(1.0, gain, 1.0, 1.0, eps=0.0)


@claim(shapes=PASSES, positive=_entries(*PASSES))
def mbmp_changes_sign_with_the_passes(
    r11: Any, r12: Any, ref11: Any, ref12: Any
) -> Any:
    """Swapping the scene and the reference flips the signal."""
    there = mbmp.mbmp_signal(r11, r12, ref11, ref12, eps=0.0)[0]
    return there + mbmp.mbmp_signal(ref11, ref12, r11, r12, eps=0.0)[0]


@claim("depth", shapes=SCENE, positive=_entries(*SCENE))
def mbmp_log_reads_the_optical_depth(depth: Any, r11: Any, r12: Any) -> Any:
    """A plume that takes exp(−τ) of band 12 gives a log signal of τ."""
    plume = r12 * jnp.exp(-depth)
    return mbmp.mbmp_log_signal(r11, plume, r11, r12, eps=0.0)[0] - depth


@claim("r11", "r12", positive=("r11", "r12"), never_positive=True)
def swir_contrast_is_at_most_one(r11: Any, r12: Any) -> Any:
    """The normalised contrast never passes 1, with the default guard."""
    return mbmp.swir_contrast(r11, r12) - 1.0
