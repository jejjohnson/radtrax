"""Proofs about the one-layer forward models, for any cross-section and scene."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from unittest import mock

import jax
import jax.numpy as jnp

from radtrax.slab import forward

from ._scalars import claim


SCENE = ("sigma", "vmr", "path", "amf", "albedo")


def _run(model: Callable[..., Any], sigma: Any, **scene: Any) -> Any:
    """Call a model of the slab with any cross-section, on JAX instead of NumPy."""
    with (
        mock.patch.object(forward, "np", jnp),
        mock.patch.object(forward, "_interp_sigma", lambda *_: sigma),
    ):
        return model(None, None, T_K=280.0, p_atm=1.0, **scene)


def _full(sigma: Any, path: Any, amf: Any, albedo: Any) -> dict[str, Any]:
    """The arguments that the models of an absolute radiance share."""
    return {
        "sigma": sigma,
        "path_length_cm": path,
        "amf": amf,
        "surface_reflectance": albedo,
    }


def _slope_error(model: Callable[..., Any], vmr: Any, **options: Any) -> Any:
    """What a model calls its Jacobian minus the derivative of its radiance."""

    def radiance(x: Any) -> Any:
        return _run(model, vmr=x, **options).radiance

    return _run(model, vmr=vmr, **options).jacobian - jax.jacfwd(radiance)(vmr)


@claim(*SCENE)
def nonlinear_jacobian_is_the_slope(
    sigma: Any, vmr: Any, path: Any, amf: Any, albedo: Any
) -> Any:
    """The hand-written Jacobian of L₀ exp(−τ) is its derivative."""
    return _slope_error(
        forward.forward_nonlinear, vmr, **_full(sigma, path, amf, albedo)
    )


@claim(*SCENE)
def maclaurin_2_jacobian_is_the_slope(
    sigma: Any, vmr: Any, path: Any, amf: Any, albedo: Any
) -> Any:
    """So is that of the second-order series.

    The third-order one holds up to rounding only: its 1/6 is a rounded number.
    """
    scene = _full(sigma, path, amf, albedo)
    return _slope_error(forward.forward_maclaurin, vmr, order=2, **scene)


@claim(*SCENE, "background")
def taylor_is_the_tangent(
    sigma: Any, vmr: Any, path: Any, amf: Any, albedo: Any, background: Any
) -> Any:
    """`forward_taylor` is the tangent of the nonlinear model at the background."""
    scene = _full(sigma, path, amf, albedo)
    exact = _run(forward.forward_nonlinear, vmr=background, **scene)
    linear = _run(
        forward.forward_taylor, vmr=vmr, vmr_background=background, **scene
    ).radiance
    return linear - (exact.radiance + exact.jacobian * (vmr - background))


@claim("sigma", "delta", "path", "amf", "albedo", "background")
def normalised_model_is_a_ratio(
    sigma: Any, delta: Any, path: Any, amf: Any, albedo: Any, background: Any
) -> Any:
    """The normalised radiance times the background's is the whole radiance."""
    scene = _full(sigma, path, amf, albedo)
    ratio = _run(
        forward.forward_nonlinear_normalized,
        sigma=sigma,
        vmr_background=background,
        delta_vmr=delta,
        path_length_cm=path,
        amf=amf,
    ).radiance
    before = _run(forward.forward_nonlinear, vmr=background, **scene).radiance
    after = _run(forward.forward_nonlinear, vmr=background + delta, **scene).radiance
    return after - ratio * before


@claim("sigma", "vmr", "path", "amf", never_positive=True)
def first_order_overstates_absorption(sigma: Any, vmr: Any, path: Any, amf: Any) -> Any:
    """1 − τ is never above exp(−τ)."""
    scene = _full(sigma, path, amf, 1.0)
    linear = _run(forward.forward_maclaurin, vmr=vmr, order=1, **scene)
    exact = _run(forward.forward_nonlinear, vmr=vmr, **scene)
    return linear.transmittance - exact.transmittance


@claim("vmr", positive=("vmr",), never_positive=True, false=True)
def second_order_overstates_it_too(vmr: Any) -> Any:
    """The second order is above exp(−τ) instead."""
    scene = _full(1e-19, 1.0, 1.0, 1.0)
    series = _run(forward.forward_maclaurin, vmr=vmr, order=2, **scene)
    exact = _run(forward.forward_nonlinear, vmr=vmr, **scene)
    return series.transmittance - exact.transmittance
