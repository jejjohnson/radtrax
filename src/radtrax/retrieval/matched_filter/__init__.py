"""Matched filter for hyperspectral methane retrieval.

The matched filter (MF) is the maximum-SNR linear detector for a known target
signature ``t(ν)`` in additive Gaussian noise with covariance ``Σ``. It is
also the **one-CG-iteration limit** of the dual / PSAS 3D-Var solver with a
flat (identity) prior — see ``notebooks/matched_filter/00_mf_derivation.md``.

Score formula (per pixel)::

    y(x) = (x − μ)ᵀ Σ⁻¹ t / (tᵀ Σ⁻¹ t)

where ``x`` is the observed spectrum, ``μ`` is the background mean, and ``t``
is the target signature — typically the radiance Jacobian ``∂L/∂VMR`` from
the Beer–Lambert forward model at the background state.

Architecture
------------
- **Estimation** (``background``, ``cluster``, ``streaming``) — statistical
  estimation uses scikit-learn (``EmpiricalCovariance``, ``LedoitWolf``,
  ``TruncatedSVD``, ``GaussianMixture``). Not differentiable — that's fine,
  MF doesn't need it.
- **Application** (``core``) — the per-pixel score evaluation runs in JAX
  and dispatches on gaussx operator structure. Covariance estimators return
  a :class:`lineax.AbstractLinearOperator` (dense, low-rank + Tikhonov via
  :class:`gaussx_linalg.LowRankUpdate`, etc.) so the kernel is single-implementation.
- **Target signatures** (``target``) — derived from an existing
  :class:`radtrax.retrieval.var3d.RadianceObservationModel` via
  :func:`jax.jvp` (directional derivatives) or a finite-amplitude secant,
  or per pixel from the layered :class:`radtrax.ForwardModel`
  (``unit_absorption_target``, radtrax#37).
  No duplicate Beer–Lambert code.
- **I/O** (``io``) — xarray wrappers for multi-scene workflows.

The derivation notebook is ported with the docs (#24).

Ported from plumax 0.1.2 at 28f257e (``plumax.matched_filter``); only import
paths changed.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # core
    "apply_pixel": ("core", "apply_pixel"),
    "apply_image": ("core", "apply_image"),
    "matched_filter_snr": ("core", "matched_filter_snr"),
    "detection_threshold": ("core", "detection_threshold"),
    "validate_mf_inputs": ("core", "validate_mf_inputs"),
    # score noise (radtrax._src, #312)
    "adaptive_score_std": ("radtrax._src.retrieval.score_noise", "adaptive_score_std"),
    "cluster_score_std": ("radtrax._src.retrieval.score_noise", "cluster_score_std"),
    "score_std": ("radtrax._src.retrieval.score_noise", "score_std"),
    # score sensitivity (radtrax._src, #311)
    "cluster_score_sensitivity": (
        "radtrax._src.retrieval.score_sensitivity",
        "cluster_score_sensitivity",
    ),
    "response_sensitivity": (
        "radtrax._src.retrieval.score_sensitivity",
        "response_sensitivity",
    ),
    "score_sensitivity": (
        "radtrax._src.retrieval.score_sensitivity",
        "score_sensitivity",
    ),
    # target
    "linear_target_from_obs": ("target", "linear_target_from_obs"),
    "nonlinear_target_from_obs": ("target", "nonlinear_target_from_obs"),
    "unit_absorption_target": ("target", "unit_absorption_target"),
    # background
    "estimate_mean": ("background", "estimate_mean"),
    "estimate_cov_empirical": ("background", "estimate_cov_empirical"),
    "estimate_cov_shrunk": ("background", "estimate_cov_shrunk"),
    "estimate_cov_lowrank": ("background", "estimate_cov_lowrank"),
    "shrink_covariance": ("background", "shrink_covariance"),
    # cluster
    "gmm_cluster_background": ("cluster", "gmm_cluster_background"),
    "adaptive_window_background": ("cluster", "adaptive_window_background"),
    "apply_adaptive_mf": ("cluster", "apply_adaptive_mf"),
    "apply_cluster_mf": ("cluster", "apply_cluster_mf"),
    "ClusterBackground": ("cluster", "ClusterBackground"),
    # streaming
    "WelfordAccumulator": ("streaming", "WelfordAccumulator"),
    "streaming_background": ("streaming", "streaming_background"),
    # io
    "apply_image_xarray": ("io", "apply_image_xarray"),
    "open_multi_scene": ("io", "open_multi_scene"),
}


def __getattr__(name: str):  # PEP 562 — lazy module attribute access
    try:
        submodule, attr = _LAZY_EXPORTS[name]
    except KeyError:
        raise AttributeError(
            f"module 'radtrax.retrieval.matched_filter' has no attribute {name!r}"
        ) from None
    # A dotted entry is a module path (the logic under radtrax._src); a bare
    # one is a submodule of this package.
    if "." not in submodule:
        submodule = f"radtrax.retrieval.matched_filter.{submodule}"
    module = importlib.import_module(submodule)
    value = getattr(module, attr)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


if TYPE_CHECKING:  # static type checkers see eagerly-imported symbols
    from radtrax._src.retrieval.score_noise import (
        adaptive_score_std,
        cluster_score_std,
        score_std,
    )
    from radtrax._src.retrieval.score_sensitivity import (
        cluster_score_sensitivity,
        response_sensitivity,
        score_sensitivity,
    )
    from radtrax.retrieval.matched_filter.background import (
        estimate_cov_empirical,
        estimate_cov_lowrank,
        estimate_cov_shrunk,
        estimate_mean,
        shrink_covariance,
    )
    from radtrax.retrieval.matched_filter.cluster import (
        ClusterBackground,
        adaptive_window_background,
        apply_adaptive_mf,
        apply_cluster_mf,
        gmm_cluster_background,
    )
    from radtrax.retrieval.matched_filter.core import (
        apply_image,
        apply_pixel,
        detection_threshold,
        matched_filter_snr,
        validate_mf_inputs,
    )
    from radtrax.retrieval.matched_filter.io import (
        apply_image_xarray,
        open_multi_scene,
    )
    from radtrax.retrieval.matched_filter.streaming import (
        WelfordAccumulator,
        streaming_background,
    )
    from radtrax.retrieval.matched_filter.target import (
        linear_target_from_obs,
        nonlinear_target_from_obs,
        unit_absorption_target,
    )


__all__ = sorted(_LAZY_EXPORTS)
