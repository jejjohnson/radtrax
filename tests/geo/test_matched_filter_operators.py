"""GeoArray matched-filter operators on the one core (radtrax#29).

Ported from geotoolz's operator-level ``tests/test_matched_filter.py``. The
expected values follow radtrax's conventions where they differ: covariances
are the ``1/n`` scatter, the adaptive window gives the population variance,
and the Gaussian mixture is scikit-learn's. They need the ``[geo]`` extra
(in the dev group).
"""

from __future__ import annotations

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest


pytestmark = pytest.mark.integration
GeoArray = pytest.importorskip("geoarray").GeoArray
rasterio = pytest.importorskip("rasterio")

from _typecheck import shapes_unchecked
from geoops.carrier import affine_of, band_names
from pipekit_ops import Operator

import radtrax.geo as rg
from geo._carriers import fill_pixel_mask, toy_geoarray
from radtrax.retrieval.matched_filter import (
    adaptive_score_std,
    apply_image,
    apply_pixel,
    cluster_score_std,
    linear_target_from_obs,
    nonlinear_target_from_obs,
    score_sensitivity,
    score_std,
)
from radtrax.retrieval.var3d import RadianceObservationModel


def _matrix(op) -> np.ndarray:
    return np.asarray(op.as_matrix())


# ── scoring ──────────────────────────────────────────────────────────────────


def test_matched_filter_recovers_known_amplitude_and_preserves_metadata() -> None:
    mean = np.array([10.0, 20.0, 30.0])
    target = np.array([1.0, 2.0, -1.0])
    amplitudes = np.array([[0.0, 1.0], [2.0, -0.5]])
    gt = toy_geoarray(mean[:, None, None] + target[:, None, None] * amplitudes)
    out = rg.MatchedFilter(mean=mean, cov_op=np.eye(3), target=target)(gt)
    np.testing.assert_allclose(np.asarray(out), amplitudes, atol=1e-12)
    assert affine_of(out) == affine_of(gt)
    assert str(out.crs) == "EPSG:32629"
    assert np.isnan(out.fill_value)


def test_scores_are_float64_whatever_the_jax_setting() -> None:
    """The operators run the core in float64 for the call only."""
    rng = np.random.default_rng(0)
    cube = rng.normal(size=(3, 5, 5))
    op = rg.MatchedFilter(mean=np.zeros(3), cov_op=np.eye(3), target=np.ones(3))
    with jax.enable_x64(False):
        out = op(cube)
        assert jnp.ones(1).dtype == jnp.float32  # the global setting is untouched
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, cube.sum(axis=0) / 3.0, rtol=1e-14)


def test_pixel_snr_threshold_and_validation() -> None:
    mean, target = np.array([1.0, 2.0]), np.array([2.0, 1.0])
    cov = np.array([[2.0, 0.0], [0.0, 1.0]])
    pixel = mean + 3.0 * target
    assert rg.MatchedFilterPixel(mean=mean, cov_op=cov, target=target)(
        pixel
    ) == pytest.approx(3.0)

    t, eye = np.array([1.0, 2.0]), np.eye(2)
    snr = rg.MatchedFilterSNR(amplitude=3.0, cov_op=eye, target=t)()
    assert snr == pytest.approx(3.0 * np.sqrt(5.0))
    assert rg.DetectionThreshold(false_alarm_rate=0.5, cov_op=eye, target=t)() == (
        pytest.approx(0.0, abs=1e-15)
    )
    assert rg.ValidateMFInputs(cov_op=eye, target=t)("ok") == "ok"
    with pytest.raises(ValueError, match="all zero"):
        rg.ValidateMFInputs(cov_op=eye, target=np.zeros(2))()
    with pytest.raises(ValueError, match="singular"):
        rg.ValidateMFInputs(cov_op=np.diag([1.0, 0.0]), target=np.array([0.0, 1.0]))()


def test_null_false_alarm_rate_matches_threshold() -> None:
    """Exceedances of the FAR-p threshold under a Gaussian null; the bound is
    three binomial standard errors of the exceedance fraction."""
    rng = np.random.default_rng(123)
    bands, n = 6, 20_000
    target = np.array([1.0, -0.5, 0.3, 0.0, 0.2, -0.1])
    cube = rng.normal(size=(n, bands)).T.reshape(bands, n, 1)
    scores = np.asarray(
        rg.MatchedFilter(mean=np.zeros(bands), cov_op=np.eye(bands), target=target)(
            toy_geoarray(cube)
        )
    ).ravel()
    for far in (0.05, 0.01):
        threshold = rg.DetectionThreshold(
            false_alarm_rate=far, cov_op=np.eye(bands), target=target
        )()
        tol = 3.0 * np.sqrt(far * (1 - far) / n)
        assert abs(float((scores > threshold).mean()) - far) < tol


# ── fitted operator ──────────────────────────────────────────────────────────


def test_first_call_fit_populates_reusable_state() -> None:
    rng = np.random.default_rng(0)
    target = np.array([0.5, 1.0])
    first, second = rng.normal(size=(2, 4, 4)), rng.normal(loc=5.0, size=(2, 4, 4))
    op = rg.MatchedFilter(target=target, cov_method="empirical")
    assert np.asarray(op(toy_geoarray(first))).shape == (4, 4)
    fitted_mean, fitted_cov = op.mean_, op.cov_op_
    assert fitted_mean is not None and fitted_cov is not None
    reused = np.asarray(op(second))
    assert op.mean_ is fitted_mean and op.cov_op_ is fitted_cov
    np.testing.assert_allclose(reused, np.asarray(op.transform(second)))


def test_fit_on_call_estimates_per_call_without_storing() -> None:
    rng = np.random.default_rng(1)
    target, cube = np.array([0.5, 1.0]), rng.normal(size=(2, 4, 4))
    op = rg.MatchedFilter(target=target, fit_on_call=True, cov_method="empirical")
    config = op.get_config()
    out = np.asarray(op(cube))
    assert op.mean_ is None and op.cov_op_ is None
    assert op.get_config() == config
    expected = rg.MatchedFilter(target=target, cov_method="empirical").fit(cube)
    np.testing.assert_allclose(out, np.asarray(expected.transform(cube)))


def test_fit_on_call_false_preserves_explicit_mean() -> None:
    fixed_mean = np.array([100.0, 200.0])
    cube = np.ones((2, 4, 4)) * fixed_mean[:, None, None]
    op = rg.MatchedFilter(
        mean=fixed_mean, target=np.array([1.0, 0.0]), cov_method="empirical"
    )
    op(toy_geoarray(cube))
    np.testing.assert_allclose(op.mean_, fixed_mean)
    assert op.cov_op_ is not None
    assert op.cov_op is None


def test_fit_transform_and_config() -> None:
    """``fit`` learns the background once; it never reaches ``get_config()``."""
    rng = np.random.default_rng(2)
    target = np.array([0.5, 1.0, -0.2])
    background, scene = rng.normal(size=(2, 3, 5, 5))
    op = rg.MatchedFilter(target=target, cov_method="empirical")
    config = op.get_config()
    with pytest.raises(ValueError, match=r"fit\(\)"):
        op.transform(scene)
    assert op.fit(background) is op
    scores = np.asarray(op.transform(scene))
    assert op.get_config() == config
    assert config["mean"] is None and config["cov_op"] is None
    expected = apply_image(
        jnp.asarray(np.moveaxis(scene, 0, -1)),
        jnp.asarray(op.mean_),
        op.cov_op_,
        jnp.asarray(target),
    )
    np.testing.assert_allclose(scores, np.asarray(expected), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(op(scene)), scores)


def test_matched_filter_satisfies_fittable_transformer() -> None:
    from pipekit_ops import FittableTransformer

    assert isinstance(rg.MatchedFilter(), FittableTransformer)


def test_first_call_fits_once_under_thread_map() -> None:
    import threading
    import time

    from pipekit_ops import ThreadMap

    rng = np.random.default_rng(4)
    scenes = [rng.normal(loc=i, size=(2, 5, 5)) for i in range(8)]
    op = rg.MatchedFilter(target=np.array([0.5, 1.0]), cov_method="empirical")
    calls, lock, fit = [], threading.Lock(), op.fit

    def slow_fit(x):
        with lock:
            calls.append(x)
        time.sleep(0.05)
        return fit(x)

    op.fit = slow_fit
    outputs = ThreadMap(op, n_workers=8)(scenes)
    assert len(calls) == 1
    for scene, out in zip(scenes, outputs, strict=True):
        np.testing.assert_allclose(np.asarray(out), np.asarray(op.transform(scene)))


@pytest.mark.parametrize("cov_method", ["empirical", "ledoit_wolf", "oas", "lowrank"])
def test_every_cov_method_scores(cov_method: str) -> None:
    rng = np.random.default_rng(6)
    cube = rng.normal(size=(4, 6, 6))
    out = rg.MatchedFilter(target=np.ones(4), cov_method=cov_method)(cube)
    assert np.isfinite(out).all()
    with pytest.raises(ValueError, match="cov_method"), shapes_unchecked():
        rg.MatchedFilter(target=np.ones(4), cov_method="nope")(cube)  # type: ignore[arg-type]


# ── estimators ───────────────────────────────────────────────────────────────


def test_estimators_return_expected_backgrounds() -> None:
    cube = np.array([[[1.0, 2.0], [3.0, 100.0]], [[10.0, 20.0], [30.0, 1000.0]]])
    gt = toy_geoarray(cube)
    np.testing.assert_allclose(rg.EstimateMean(method="median")(gt), [2.5, 25.0])
    cov = rg.EstimateCovEmpirical(mean=np.zeros(2), ridge=1e-6)(gt)
    assert isinstance(cov, lx.AbstractLinearOperator)
    assert np.all(np.linalg.eigvalsh(_matrix(cov)) > 0)
    # About a given mean it is the 1/n second moment, plus the ridge.
    samples = cube.reshape(2, -1).T
    np.testing.assert_allclose(
        _matrix(cov), samples.T @ samples / 4 + 1e-6 * np.eye(2), rtol=1e-12
    )


def test_estimator_ops_accept_plain_ndarray_input() -> None:
    cube = _ndarray_cube()
    gt = toy_geoarray(cube)
    np.testing.assert_allclose(
        rg.EstimateMean(method="median")(cube), rg.EstimateMean(method="median")(gt)
    )
    np.testing.assert_allclose(
        _matrix(rg.EstimateCovShrunk()(cube)), _matrix(rg.EstimateCovShrunk()(gt))
    )
    assert rg.AdaptiveWindowBackground(window=3)(cube).mean.shape == cube.shape
    streaming = rg.StreamingBackground(cov_kind="empirical")([cube, gt])
    np.testing.assert_allclose(streaming.mean, cube.reshape(3, -1).mean(axis=1))


def test_streaming_background_matches_batch_estimators() -> None:
    from sklearn.covariance import ledoit_wolf

    rng = np.random.default_rng(8)
    cube_a, cube_b = rng.normal(size=(2, 3, 4, 5))
    stacked = np.concatenate([cube_a.reshape(3, -1), cube_b.reshape(3, -1)], axis=1).T
    empirical = rg.StreamingBackground(cov_kind="empirical", ridge=0.0)(
        [toy_geoarray(cube_a), cube_b]
    )
    np.testing.assert_allclose(empirical.mean, stacked.mean(axis=0), rtol=1e-12)
    np.testing.assert_allclose(
        _matrix(empirical.cov_op), np.cov(stacked, rowvar=False, ddof=0), rtol=1e-12
    )
    shrunk = rg.StreamingBackground()([cube_a, cube_b])  # Ledoit–Wolf, 1e-8 ridge
    ref, _ = ledoit_wolf(stacked)
    np.testing.assert_allclose(
        _matrix(shrunk.cov_op), ref + 1e-8 * np.eye(3), rtol=1e-10
    )
    with pytest.raises(ValueError, match="at least one cube"):
        rg.StreamingBackground()([])


def test_lowrank_estimator_matches_core() -> None:
    from radtrax.retrieval.matched_filter import estimate_cov_lowrank

    rng = np.random.default_rng(9)
    cube = rng.normal(size=(5, 6, 6))
    op = rg.EstimateCovLowRank(rank=2, tikhonov=1e-2)(cube)
    ref = estimate_cov_lowrank(np.moveaxis(cube, 0, -1), rank=2, tikhonov=1e-2)
    # Same rows, same key, same jitted SVD: equal up to rounding.
    np.testing.assert_allclose(_matrix(op), _matrix(ref), rtol=1e-12)


# ── cluster and adaptive backgrounds ─────────────────────────────────────────


def _ndarray_cube() -> np.ndarray:
    """Bimodal ``(3, 4, 4)`` cube, so a two-component mixture splits cleanly."""
    rng = np.random.default_rng(7)
    cube = 0.01 * rng.normal(size=(3, 4, 4)) + np.array([5.0, 6.0, 7.0])[:, None, None]
    cube[:, :, 2:] += 10.0
    return cube


def test_cluster_background_and_dispatch_are_reproducible() -> None:
    target = np.array([0.5, 1.0, -0.5])
    gt = toy_geoarray(_ndarray_cube())
    bg1 = rg.GMMClusterBackground(n_clusters=2, seed=4)(gt)
    bg2 = rg.GMMClusterBackground(n_clusters=2, seed=4)(gt)
    np.testing.assert_array_equal(np.asarray(bg1.labels), np.asarray(bg2.labels))
    assert np.asarray(bg1.labels).shape == (4, 4)
    out = rg.ApplyClusterMF(target=target)(gt, bg1)
    labels = np.asarray(bg1.labels).reshape(-1)
    samples = np.asarray(gt).reshape(3, -1).T
    expected = np.array(
        [
            float(
                apply_pixel(
                    jnp.asarray(x),
                    bg1.means[k],
                    bg1.cov_operators[k],
                    jnp.asarray(target),
                )
            )
            for x, k in zip(samples, labels, strict=True)
        ]
    ).reshape(4, 4)
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-12)
    assert affine_of(out) == affine_of(gt)
    with pytest.raises(ValueError, match="labels shape"):
        rg.ApplyClusterMF(target=target)(_ndarray_cube()[:, :2], bg1)


def _brute_force_adaptive_mf(
    cube: np.ndarray, target: np.ndarray, window: int, ridge: float
) -> np.ndarray:
    """Per-pixel loop: reflect-padded window mean / population variance."""
    half = window // 2
    # scipy.ndimage mode="reflect" is numpy's half-sample "symmetric".
    padded = np.pad(cube, ((0, 0), (half, half), (half, half)), mode="symmetric")
    c, h, w = cube.shape
    out = np.empty((h, w))
    for i in range(h):
        for j in range(w):
            win = padded[:, i : i + window, j : j + window].reshape(c, -1)
            mu, var = win.mean(axis=1), win.var(axis=1) + ridge
            out[i, j] = np.sum(target * (cube[:, i, j] - mu) / var) / np.sum(
                target**2 / var
            )
    return out


def test_apply_adaptive_mf_matches_brute_force() -> None:
    rng = np.random.default_rng(11)
    cube = rng.normal(loc=[[[1.0]], [[2.0]], [[3.0]]], size=(3, 9, 7))
    target = np.array([0.5, 1.0, -0.5])
    cube[:, 4, 3] += target
    gt = toy_geoarray(cube)
    bg = rg.AdaptiveWindowBackground(window=5)(gt)
    for ridge in (0.0, 0.3):
        out = rg.ApplyAdaptiveMF(target=target, ridge=ridge)(gt, bg)
        assert isinstance(out, GeoArray) and out.shape == (9, 7)
        np.testing.assert_allclose(
            np.asarray(out),
            _brute_force_adaptive_mf(cube, target, window=5, ridge=ridge),
            rtol=1e-12,
            atol=1e-13,
        )
    with pytest.raises(ValueError, match="ridge"):
        rg.ApplyAdaptiveMF(target=target, ridge=-1.0)(gt, bg)
    # A flat band has zero variance: unscoreable without a ridge.
    flat = cube.copy()
    flat[0] = 1.0
    flat_bg = rg.AdaptiveWindowBackground(window=3)(flat)
    assert np.isnan(rg.ApplyAdaptiveMF(target=target)(flat, flat_bg)).all()
    assert np.isfinite(
        rg.ApplyAdaptiveMF(target=target, ridge=1e-3)(flat, flat_bg)
    ).all()


def _assert_score_and_std(
    with_std: GeoArray | np.ndarray,
    score: GeoArray | np.ndarray,
    std: np.ndarray,
) -> None:
    """Band ``score`` is the plain map, band ``std`` the noise, one fill pattern."""
    values = np.asarray(with_std)
    np.testing.assert_array_equal(values[..., 0, :, :], np.asarray(score))
    np.testing.assert_array_equal(
        np.isnan(values[..., 1, :, :]), np.isnan(np.asarray(score))
    )
    finite = np.isfinite(values[..., 1, :, :])
    expected = np.broadcast_to(std, finite.shape)
    np.testing.assert_allclose(
        values[..., 1, :, :][finite], expected[finite], rtol=1e-12
    )


@pytest.mark.parametrize("operator", ["matched_filter", "cluster", "adaptive"])
def test_return_std_adds_a_std_band(operator: str) -> None:
    """``return_std=True``: bands ``score`` and ``std`` on the input's grid (#312)."""
    gt = toy_geoarray(_ndarray_cube(), with_fill_pixels=True)
    valid = ~fill_pixel_mask(gt.shape)
    target = np.array([0.5, 1.0, -0.5])
    if operator == "matched_filter":
        mean, cov = np.array([5.0, 6.0, 7.0]), np.diag([1.0, 2.0, 4.0])
        plain = rg.MatchedFilter(mean=mean, cov_op=cov, target=target)(gt)
        op = rg.MatchedFilter(mean=mean, cov_op=cov, target=target, return_std=True)
        out = op(gt)
        std = np.asarray(score_std(lx.MatrixLinearOperator(jnp.asarray(cov)), target))
    elif operator == "cluster":
        cluster = rg.GMMClusterBackground(n_clusters=2, seed=4)(gt)
        plain = rg.ApplyClusterMF(target=target)(gt, cluster)
        out = rg.ApplyClusterMF(target=target, return_std=True)(gt, cluster)
        std = np.asarray(cluster_score_std(cluster, jnp.asarray(target)))
        assert len(np.unique(std[valid])) == 2  # one noise per cluster
    else:
        background = rg.AdaptiveWindowBackground(window=3)(gt)
        plain = rg.ApplyAdaptiveMF(target=target, ridge=1e-4)(gt, background)
        out = rg.ApplyAdaptiveMF(target=target, ridge=1e-4, return_std=True)(
            gt, background
        )
        variance = np.moveaxis(background.variance, 0, -1)
        std = np.asarray(adaptive_score_std(variance, target, ridge=1e-4))
    assert isinstance(out, GeoArray) and out.shape == (2, 4, 4)
    assert band_names(out) == ["score", "std"]
    assert affine_of(out) == affine_of(gt) and np.isnan(out.fill_value)
    assert np.isnan(np.asarray(out)[:, ~valid]).all()
    _assert_score_and_std(out, plain, std)


def test_return_std_on_a_time_stack_and_a_plain_array() -> None:
    rng = np.random.default_rng(5)
    stack = rng.normal(size=(2, 3, 6, 6))
    op = rg.MatchedFilter(target=np.ones(3), return_std=True)
    out = op(toy_geoarray(stack))
    assert out.shape == (2, 2, 6, 6)
    plain = rg.MatchedFilter(mean=op.mean_, cov_op=op.cov_op_, target=np.ones(3))
    std = score_std(
        lx.MatrixLinearOperator(jnp.asarray(_matrix(op.cov_op_))), np.ones(3)
    )
    _assert_score_and_std(out, plain(stack)[:, 0], np.asarray(std))
    array_out = op.transform(stack[0])
    assert isinstance(array_out, np.ndarray) and array_out.shape == (2, 6, 6)


def test_return_std_keeps_the_carrier_contract() -> None:
    from geoops.testing import check_operator

    gt, _, _ = _fill_cube(-9999.0)
    gt = gt.replace(attrs={"band_names": ["b1", "b2", "b3"]})
    op = rg.MatchedFilter(target=np.array([1.0, 0.5, -1.0]), return_std=True)
    check_operator(op, gt)


def test_sensitivity_map_is_the_brightness_of_a_scaled_mean() -> None:
    """With t = μ ⊙ k (the default), a pixel ρ μ has sensitivity ρ (#311)."""
    mean = np.array([5.0, 6.0, 7.0])
    unit_absorption = np.array([-0.2, -1.0, 0.0])
    brightness = np.array([[1.0, 2.0], [0.5, 1.5]])
    gt = toy_geoarray(mean[:, None, None] * brightness)
    op = rg.MatchedFilterSensitivity(
        unit_absorption=unit_absorption, mean=mean, cov_op=np.diag([1.0, 2.0, 3.0])
    )
    out = op(gt)
    assert isinstance(out, GeoArray) and out.shape == (2, 2)
    assert affine_of(out) == affine_of(gt) and np.isnan(out.fill_value)
    np.testing.assert_allclose(np.asarray(out), brightness, rtol=1e-12)


def test_sensitivity_map_fits_the_background_once_and_skips_fill_pixels() -> None:
    gt, valid, _ = _fill_cube(-9999.0)
    unit_absorption = np.array([-0.5, -1.0, -0.1])
    target = np.array([1.0, 0.5, -1.0])
    op = rg.MatchedFilterSensitivity(unit_absorption=unit_absorption, target=target)
    out = np.asarray(op(gt))
    assert op.mean_ is not None and op.cov_op_ is not None
    assert np.isnan(out[~valid]).all() and np.isfinite(out[valid]).all()
    radiance = np.moveaxis(np.asarray(gt), 0, -1)[valid]
    expected = score_sensitivity(
        jnp.asarray(radiance),
        lx.MatrixLinearOperator(jnp.asarray(_matrix(op.cov_op_))),
        jnp.asarray(target),
        jnp.asarray(unit_absorption),
    )
    np.testing.assert_allclose(out[valid], expected, rtol=1e-10)
    assert "mean_" not in op.get_config()


def test_sensitivity_map_keeps_the_carrier_contract() -> None:
    from geoops.testing import check_operator

    gt, _, _ = _fill_cube(-9999.0)
    gt = gt.replace(attrs={"band_names": ["b1", "b2", "b3"]})
    op = rg.MatchedFilterSensitivity(unit_absorption=np.array([-0.5, -1.0, -0.1]))
    check_operator(op, gt)


def test_adaptive_guard_window_excludes_the_pixel_itself() -> None:
    rng = np.random.default_rng(12)
    cube = rng.normal(size=(2, 7, 7))
    bg = rg.AdaptiveWindowBackground(window=3, guard_window=1)(cube)
    ring = np.delete(cube[:, 2:5, 2:5].reshape(2, -1), 4, axis=1)
    np.testing.assert_allclose(bg.mean[:, 3, 3], ring.mean(axis=1), rtol=1e-12)
    np.testing.assert_allclose(bg.variance[:, 3, 3], ring.var(axis=1), rtol=1e-10)


# ── targets ──────────────────────────────────────────────────────────────────


def test_linear_target_from_a_callable_matches_finite_difference() -> None:
    a = np.array([0.5, -1.0, 2.0])

    def obs_model(x: np.ndarray) -> np.ndarray:
        return (x * a[:, None, None]).sum(axis=(1, 2))

    target = rg.LinearTargetFromObs(obs_model=obs_model)(
        toy_geoarray(np.zeros((3, 2, 3)))
    )
    # A linear model: the finite difference is exact up to round-off.
    np.testing.assert_allclose(target, a * 2 * 3, rtol=1e-9)


@pytest.fixture
def obs_at_background(synthetic_lut, hyperspectral_srf) -> RadianceObservationModel:
    """The var3d fixture model about a methane background of 1.9 ppm.

    A non-zero reference, so a default background of zeros would be caught
    (Beer–Lambert is nonlinear in the VMR).
    """
    return RadianceObservationModel.from_lut(
        synthetic_lut,
        srf=hyperspectral_srf,
        T_K=280.0,
        p_atm=1.0,
        path_length_cm=8.4e5,
        amf=2.0,
        vmr_reference=1.9e-6,
    )


def test_targets_from_an_observation_model_use_the_core(obs_at_background) -> None:
    """An observation model gets the core's exact JVP (and finite amplitude)."""
    obs = obs_at_background
    shape = (4, 5)
    gt = np.zeros((obs.n_bands, *shape))
    background = jnp.full(shape, 1.9e-6)
    np.testing.assert_array_equal(
        rg.LinearTargetFromObs(obs_model=obs)(gt),
        np.asarray(linear_target_from_obs(obs, background)),
    )
    np.testing.assert_array_equal(
        rg.LinearTargetFromObs(obs_model=obs, pattern="impulse", pixel=(1, 2))(gt),
        np.asarray(
            linear_target_from_obs(obs, background, pattern="impulse", pixel=(1, 2))
        ),
    )
    np.testing.assert_array_equal(
        rg.NonlinearTargetFromObs(obs_model=obs, amplitude=5e-7)(gt),
        np.asarray(nonlinear_target_from_obs(obs, background, amplitude=5e-7)),
    )
    # The band axis need not be first: the grid comes from the other axes.
    np.testing.assert_array_equal(
        rg.LinearTargetFromObs(obs_model=obs, axis=-1)(np.moveaxis(gt, 0, -1)),
        np.asarray(linear_target_from_obs(obs, background)),
    )


def test_callable_target_matches_the_jvp_at_vmr_scale(obs_at_background) -> None:
    """The central difference, with its step relative to a ~2e-6 state, agrees
    with the exact JVP. Bound, relative to the target's scale: truncation
    ~(a·h)²/6 ≈ 1e-10 for Δτ = a·h ≈ 2e-5, round-off ~1e-16/2e-5 ≈ 5e-12;
    1e-8 leaves room above both."""
    obs = obs_at_background
    shape = (4, 5)
    forward = obs.make_forward()

    def band_first(vmr: np.ndarray) -> np.ndarray:
        return np.moveaxis(np.asarray(forward(jnp.asarray(vmr))), -1, 0)

    gt = np.zeros((obs.n_bands, *shape))
    background = np.full(shape, 1.9e-6)
    target = rg.LinearTargetFromObs(obs_model=band_first, vmr_background=background)(gt)
    exact = np.asarray(linear_target_from_obs(obs, jnp.asarray(background)))
    # Entries span ~1e-198 to ~1e5 (line wings to centres): bound the error
    # against the target's scale, not entry by entry.
    np.testing.assert_allclose(target, exact, rtol=0, atol=1e-8 * np.max(np.abs(exact)))
    # A band-last response is caught, not averaged over the wrong axis.
    with pytest.raises(ValueError, match="band axis"):
        rg.LinearTargetFromObs(obs_model=forward, vmr_background=background)(gt)
    with pytest.raises(TypeError, match="callable"):
        rg.LinearTargetFromObs(obs_model="not callable")(gt)


def test_nonlinear_target_from_obs_amplitude_difference() -> None:
    def obs_model(x: np.ndarray) -> np.ndarray:
        return (x**2).mean(axis=(1, 2))

    target = rg.NonlinearTargetFromObs(obs_model=obs_model, amplitude=0.5)(
        toy_geoarray(np.full((2, 3, 3), 1.0))
    )
    # y(1) = 1, y(1.5) = 2.25: the difference is 1.25 per band, exactly.
    np.testing.assert_allclose(target, np.full(2, 1.25), rtol=1e-15)


@pytest.mark.parametrize(
    ("pattern", "pixel", "total"),
    [("impulse", None, 3.0), ("impulse", (1, 2), 3.0), ("uniform", None, 48.0)],
)
def test_target_pattern_on_a_carriers_values_returns_plain_array(
    pattern: str, pixel: tuple[int, int] | None, total: float
) -> None:
    from radtrax.geo.matched_filter import _target_pattern

    out = _target_pattern(
        np.asarray(toy_geoarray(np.ones((3, 4, 4)))),
        pattern=pattern,
        pixel=pixel,
        axis=-3,
    )
    assert type(out) is np.ndarray
    assert out.shape == (3, 4, 4) and out.sum() == total
    if pattern == "impulse":
        # Every band of one pixel: the centre by default, as in the core.
        i, j = pixel or (2, 2)
        assert (out[:, i, j] == 1.0).all()
    # A 2-D state has no band axis: the impulse is one pixel.
    flat = _target_pattern(np.ones((4, 4)), pattern="impulse", pixel=(1, 2), axis=None)
    assert flat.sum() == 1.0 and flat[1, 2] == 1.0
    with pytest.raises(ValueError, match="non-band axes"):
        _target_pattern(np.ones((3, 4, 4)), pattern="impulse", pixel=(1,), axis=-3)
    with pytest.raises(ValueError, match="unknown target pattern"):
        _target_pattern(np.ones((3, 4, 4)), pattern="nope", pixel=None, axis=-3)


def test_column_enhancement_end_to_end() -> None:
    rng = np.random.default_rng(0)
    bg_mean = np.array([10.0, 11.0, 12.0, 13.0])
    gt = toy_geoarray(bg_mean[:, None, None] + rng.normal(size=(4, 5, 6)) * 0.01)
    out = rg.ColumnEnhancement()(gt)
    assert np.asarray(out).shape == (5, 6)
    # A unit target on noise of std 0.01 in 4 bands scores with std
    # σ = 1/√(tᵀΣ⁻¹t) = 0.005; centring on the median adds an offset of the
    # same order, so six standard errors σ/√30 bound the mean score.
    assert abs(float(np.asarray(out).mean())) < 6 * 0.005 / np.sqrt(30)
    assert affine_of(out) == affine_of(gt)
    lowrank = rg.ColumnEnhancement(cov_method="lowrank", rank=2)(gt)
    assert np.isfinite(lowrank).all()

    def obs_model(x: np.ndarray) -> np.ndarray:
        return x.mean(axis=(1, 2))

    with_target = rg.ColumnEnhancement(obs_model=obs_model)(gt)
    assert np.isfinite(with_target).all()


# ── carriers, nodata and stacks ──────────────────────────────────────────────


def _run_matched_filter(cube):
    return rg.MatchedFilter(
        mean=np.array([5.0, 6.0, 7.0]),
        cov_op=np.eye(3),
        target=np.array([1.0, -0.5, 0.25]),
    )(cube)


def _run_apply_cluster_mf(cube):
    bg = rg.GMMClusterBackground(n_clusters=2, seed=0)(cube)
    return rg.ApplyClusterMF(target=np.array([1.0, -0.5, 0.25]))(cube, bg)


def _run_column_enhancement(cube):
    return rg.ColumnEnhancement()(cube)


@pytest.mark.parametrize(
    "run_op",
    [_run_matched_filter, _run_apply_cluster_mf, _run_column_enhancement],
    ids=["matched_filter", "apply_cluster_mf", "column_enhancement"],
)
def test_score_map_ops_support_plain_ndarray_carrier(run_op) -> None:
    cube = _ndarray_cube()
    out_arr, out_gt = run_op(cube), run_op(toy_geoarray(cube))
    assert type(out_arr) is np.ndarray
    assert isinstance(out_gt, GeoArray)
    np.testing.assert_allclose(out_arr, np.asarray(out_gt))


def _fill_cube(fill: float) -> tuple[GeoArray, np.ndarray, np.ndarray]:
    """``(3, 4, 4)`` cube with two fill pixels, its valid mask, the valid-only cube."""
    rng = np.random.default_rng(3)
    values = rng.normal(loc=[[[1.0]], [[2.0]], [[3.0]]], size=(3, 4, 4))
    gt = toy_geoarray(values, fill_value=fill, with_fill_pixels=True)
    valid = ~fill_pixel_mask(values.shape)
    return gt, valid, values[:, valid][:, :, None]


@pytest.mark.parametrize("fill", [-9999.0, np.nan], ids=["fill-9999", "fill-nan"])
@pytest.mark.parametrize(
    "case",
    [
        "estimate_mean",
        "cov_empirical",
        "cov_shrunk",
        "cov_lowrank",
        "matched_filter",
        "cluster",
        "adaptive_window",
        "streaming",
    ],
)
def test_fill_pixels_are_excluded(case: str, fill: float) -> None:
    """Fill pixels never enter a statistic; score maps hold NaN there."""
    gt, valid, clean = _fill_cube(fill)
    target = np.array([1.0, 0.5, -1.0])

    def assert_fill(out: GeoArray) -> None:
        assert np.isnan(out.fill_value)
        values = np.asarray(out)
        assert np.isnan(values[~valid]).all()
        assert np.isfinite(values[valid]).all()

    if case == "estimate_mean":
        for method in ("mean", "median", "trimmed", "huber"):
            np.testing.assert_allclose(
                rg.EstimateMean(method=method)(gt),
                rg.EstimateMean(method=method)(clean),
            )
    elif case == "cov_empirical":
        np.testing.assert_allclose(
            _matrix(rg.EstimateCovEmpirical()(gt)),
            _matrix(rg.EstimateCovEmpirical()(clean)),
        )
    elif case == "cov_shrunk":
        np.testing.assert_allclose(
            _matrix(rg.EstimateCovShrunk()(gt)), _matrix(rg.EstimateCovShrunk()(clean))
        )
    elif case == "cov_lowrank":
        np.testing.assert_allclose(
            _matrix(rg.EstimateCovLowRank(rank=2)(gt)),
            _matrix(rg.EstimateCovLowRank(rank=2)(clean)),
            rtol=1e-12,
        )
    elif case == "matched_filter":
        op = rg.MatchedFilter(target=target, mean_method="mean")
        out = op(gt)
        np.testing.assert_allclose(op.mean_, clean.reshape(3, -1).mean(axis=1))
        ref = rg.MatchedFilter(target=target, mean_method="mean")(clean)
        np.testing.assert_allclose(np.asarray(out)[valid], np.asarray(ref).ravel())
        assert_fill(out)
    elif case == "cluster":
        cluster = rg.GMMClusterBackground(n_clusters=2)(gt)
        labels = np.asarray(cluster.labels)
        assert (labels[~valid] == -1).all() and (labels[valid] >= 0).all()
        assert all(np.isfinite(np.asarray(m)).all() for m in cluster.means)
        assert_fill(rg.ApplyClusterMF(target=target)(gt, cluster))
    elif case == "adaptive_window":
        bg = rg.AdaptiveWindowBackground(window=3)(gt)
        assert (
            np.isnan(bg.mean[:, ~valid]).all()
            and np.isnan(bg.variance[:, ~valid]).all()
        )
        # Pixel (1, 1): its 3×3 window holds the (0, 0) fill pixel.
        window = np.asarray(gt)[:, 0:3, 0:3].reshape(3, -1)[:, 1:]
        np.testing.assert_allclose(bg.mean[:, 1, 1], window.mean(axis=1), rtol=1e-12)
        np.testing.assert_allclose(bg.variance[:, 1, 1], window.var(axis=1), rtol=1e-10)
        assert_fill(rg.ApplyAdaptiveMF(target=target)(gt, bg))
    elif case == "streaming":
        result = rg.StreamingBackground(cov_kind="empirical")([gt, gt])
        expected = rg.StreamingBackground(cov_kind="empirical")([clean, clean])
        np.testing.assert_allclose(result.mean, expected.mean)
        np.testing.assert_allclose(_matrix(result.cov_op), _matrix(expected.cov_op))


def test_4d_time_stack() -> None:
    """One background over every frame; score maps come back ``(T, 1, H, W)``."""
    rng = np.random.default_rng(5)
    stack = toy_geoarray(rng.normal(size=(2, 3, 6, 6)))
    samples = np.moveaxis(np.asarray(stack), 1, -1).reshape(-1, 3)
    np.testing.assert_allclose(
        rg.EstimateMean(method="mean")(stack), samples.mean(axis=0)
    )
    op = rg.MatchedFilter(target=np.ones(3))
    scores = op(stack)
    assert isinstance(scores, GeoArray) and scores.shape == (2, 1, 6, 6)
    # One background for the stack; each frame scores as on its own.
    for t in range(2):
        np.testing.assert_allclose(
            np.asarray(scores)[t, 0],
            np.asarray(op.transform(np.asarray(stack)[t])),
            rtol=1e-12,
        )
    holed = np.asarray(stack).copy()
    holed[1, :, 2, 3] = np.nan
    holed_scores = np.asarray(op.transform(holed))
    assert np.isnan(holed_scores[1, 0, 2, 3])
    assert np.isfinite(holed_scores).sum() == 71
    with pytest.raises(ValueError, match="MatchedFilter: spectral axis -3"):
        rg.MatchedFilter(target=np.ones(3))(toy_geoarray(np.ones((6, 6))))
    with pytest.raises(ValueError, match="AdaptiveWindowBackground"):
        rg.AdaptiveWindowBackground(window=3)(stack)


# ── configs and the operator contract ────────────────────────────────────────


def _configurable_ops() -> list[Operator]:
    target, cov, mean = np.array([1.0, 2.0]), np.eye(2), np.zeros(2)
    return [
        rg.MatchedFilter(target=target, cov_op=cov, mean=mean),
        rg.MatchedFilter(target=target),
        rg.MatchedFilter(target=target, return_std=True),
        rg.MatchedFilterSensitivity(unit_absorption=target),
        rg.MatchedFilterSensitivity(
            unit_absorption=target, target=target, mean=mean, cov_op=cov
        ),
        rg.MatchedFilterPixel(mean=mean, cov_op=cov, target=target),
        rg.MatchedFilterSNR(amplitude=1.0, cov_op=cov, target=target),
        rg.DetectionThreshold(false_alarm_rate=0.05, cov_op=cov, target=target),
        rg.ValidateMFInputs(cov_op=cov, target=target),
        rg.EstimateMean(method="huber"),
        rg.EstimateCovEmpirical(mean=mean, ridge=0.1),
        rg.EstimateCovShrunk(method="oas"),
        rg.EstimateCovLowRank(rank=3),
        rg.GMMClusterBackground(n_clusters=3, bayesian=True),
        rg.AdaptiveWindowBackground(window=5, guard_window=1),
        rg.ApplyClusterMF(target=target),
        rg.ApplyClusterMF(target=target, return_std=True),
        rg.ApplyAdaptiveMF(target=target, ridge=0.1),
        rg.ApplyAdaptiveMF(target=target, ridge=0.1, return_std=True),
        rg.StreamingBackground(cov_kind="oas"),
        rg.ColumnEnhancement(cov_method="lowrank", rank=4),
    ]


@pytest.mark.parametrize("op", _configurable_ops(), ids=lambda op: type(op).__name__)
def test_every_operator_round_trips_through_its_config(op: Operator) -> None:
    """Strict JSON, and ``from_state`` rebuilds an operator with the same config."""
    state = json.loads(json.dumps(op.state, allow_nan=False))
    clone = Operator.from_state(state)
    assert type(clone) is type(op)
    assert clone.get_config() == op.get_config()


def test_config_reload_restores_arrays_and_operators() -> None:
    op = rg.MatchedFilter(
        mean=np.zeros(2),
        cov_op=lx.MatrixLinearOperator(jnp.eye(2)),
        target=np.ones(2),
    )
    clone = Operator.from_state(json.loads(json.dumps(op.state)))
    assert isinstance(clone.mean, np.ndarray)
    assert isinstance(clone.cov_op, np.ndarray)
    assert isinstance(clone.target, np.ndarray)
    cube = np.random.default_rng(3).normal(size=(2, 3, 3))
    np.testing.assert_allclose(np.asarray(clone(cube)), np.asarray(op(cube)))


def test_obs_model_operators_are_forbid_in_yaml() -> None:
    assert rg.LinearTargetFromObs.forbid_in_yaml is True
    assert rg.NonlinearTargetFromObs.forbid_in_yaml is True
    op = rg.NonlinearTargetFromObs(
        obs_model=np.sum, amplitude=0.5, pattern=np.ones((1, 2))
    )
    assert op.get_config()["obs_model"] == "sum"
    assert op.get_config()["pattern"] == [[1.0, 1.0]]


def test_column_enhancement_obs_model_refuses_reload() -> None:
    def obs_model(state: object) -> object:
        return state

    op = rg.ColumnEnhancement(obs_model=obs_model)
    assert op.get_config()["obs_model"] == {"callable": "obs_model"}
    # pipekit-ops hands the summary back to the constructor, which refuses it
    with pytest.raises(TypeError, match="config summary"):
        Operator.from_state(json.loads(json.dumps(op.state)))
    with pytest.raises(TypeError, match="config summary"):
        rg.ColumnEnhancement(obs_model={"callable": "obs_model"})
    plain = rg.ColumnEnhancement()
    assert Operator.from_state(plain.state).get_config() == plain.get_config()


def test_matched_filter_keeps_the_carrier_contract() -> None:
    """geotoolz's own checker: config, graph mode, carrier, attrs, fills, stacks.

    ``ColumnEnhancement`` is left out: it fits one background over a whole
    ``(T, C, H, W)`` stack by design, which the checker's frame-by-frame rule
    rejects (geotoolz exempts it in its own contract test for that reason).
    """
    from geoops.testing import check_operator

    gt, _, _ = _fill_cube(-9999.0)
    gt = gt.replace(attrs={"band_names": ["b1", "b2", "b3"]})
    check_operator(rg.MatchedFilter(target=np.array([1.0, 0.5, -1.0])), gt)


def test_traceable_callable_target_is_the_exact_jvp() -> None:
    """A JAX-traceable callable is differentiated, not finite-differenced: at a
    zero state with exp(1e4·x) a 1e-4 step would give ~11752, the JVP 1e4."""

    def obs_model(x: jax.Array) -> jax.Array:
        return jnp.exp(1e4 * x).mean(axis=(1, 2))

    target = rg.LinearTargetFromObs(obs_model=obs_model)(np.zeros((3, 2, 2)))
    np.testing.assert_allclose(target, np.full(3, 1e4), rtol=1e-14)


def test_callable_target_state_has_no_nodata() -> None:
    """Fill pixels become the band means, so an aggregating callable stays finite."""
    gt, _, _ = _fill_cube(-9999.0)
    target = rg.LinearTargetFromObs(obs_model=lambda x: x.sum(axis=(1, 2)))(gt)
    # d/dα Σ (x + α) over the 16 pixels of each band.
    np.testing.assert_allclose(target, np.full(3, 16.0), rtol=1e-14)


def test_cube_shaped_background_keeps_its_band_axis() -> None:
    """An impulse at a two-coordinate pixel perturbs every band there."""
    background = np.ones((3, 4, 5))
    op = rg.LinearTargetFromObs(
        obs_model=lambda x: x[:, 1, 2] * jnp.array([1.0, 2.0, 3.0]),
        vmr_background=background,
        pattern="impulse",
        pixel=(1, 2),
    )
    np.testing.assert_allclose(op(np.zeros((3, 4, 5))), [1.0, 2.0, 3.0], rtol=1e-14)


def test_numpy_callable_at_a_zero_state_takes_the_given_step() -> None:
    """A NumPy callable at zero has no state scale: fd_step sets the step.
    Central-difference error (k·h)²/6 ≈ 1.7e-7 for k = 1e4, h = 1e-7."""

    def obs_model(x: np.ndarray) -> np.ndarray:
        return np.exp(1e4 * np.asarray(x)).mean(axis=(1, 2))  # not traceable

    cube = np.zeros((3, 2, 2))
    default = rg.LinearTargetFromObs(obs_model=obs_model)(cube)
    np.testing.assert_allclose(default, np.full(3, np.sinh(1.0) / 1e-4), rtol=1e-12)
    scaled = rg.LinearTargetFromObs(obs_model=obs_model, fd_step=1e-7)(cube)
    np.testing.assert_allclose(scaled, np.full(3, 1e4), rtol=1e-6)


def test_column_enhancement_forwards_the_target_state(obs_at_background) -> None:
    """With a GSD the target's state lives on the high-resolution grid; a
    varying background there changes the (nonlinear) target at the centre."""
    from radtrax.instrument.psf import GroundSamplingDistance

    obs = eqx.tree_at(
        lambda m: m.gsd,
        obs_at_background,
        GroundSamplingDistance(downsample_factor=2),
        is_leaf=lambda x: x is None,
    )
    hr = 1.9e-6 * (1.0 + jnp.linspace(0.0, 4.0, 80).reshape(8, 10))
    rng = np.random.default_rng(13)
    cube = 1.0 + 0.01 * rng.normal(size=(obs.n_bands, 4, 5))
    op = rg.ColumnEnhancement(obs_model=obs, vmr_background=np.asarray(hr))
    expected_target = np.asarray(linear_target_from_obs(obs, hr))
    default_target = np.asarray(linear_target_from_obs(obs, jnp.full((4, 5), 1.9e-6)))
    assert not np.allclose(expected_target, default_target)
    mean = rg.EstimateMean(method="median")(cube)
    cov = rg.EstimateCovShrunk(mean=mean)(cube)
    expected = rg.MatchedFilter(mean=mean, cov_op=cov, target=expected_target)(cube)
    np.testing.assert_allclose(np.asarray(op(cube)), np.asarray(expected), rtol=1e-10)
    assert len(op.get_config()["vmr_background"]) == 8
    pixel = rg.ColumnEnhancement(target_pattern="impulse", target_pixel=(1, 2))
    assert Operator.from_state(pixel.state).get_config() == pixel.get_config()


def test_column_enhancement_forwards_fd_step() -> None:
    """The fd_step escape hatch reaches the target inside ColumnEnhancement."""

    def obs_model(x: np.ndarray) -> np.ndarray:
        return np.exp(1e4 * np.asarray(x)).mean(axis=(1, 2))  # not traceable

    rng = np.random.default_rng(14)
    cube = 0.01 * rng.normal(size=(3, 5, 6))
    state = np.zeros_like(cube)
    op = rg.ColumnEnhancement(obs_model=obs_model, vmr_background=state, fd_step=1e-7)
    # The target is 1e4 per band (to (k·h)²/6 ≈ 1.7e-7); the scores scale as 1/t.
    mean = rg.EstimateMean(method="median")(cube)
    cov = rg.EstimateCovShrunk(mean=mean)(cube)
    expected = rg.MatchedFilter(mean=mean, cov_op=cov, target=np.full(3, 1e4))(cube)
    np.testing.assert_allclose(op(cube), expected, rtol=1e-6)
    assert op.get_config()["fd_step"] == 1e-7


# ── fingerprints (radtrax#350) ───────────────────────────────────────────────


class _ScaledObs(Operator):
    """An observation model that is an Operator: ``y = scale · x``."""

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def _apply(self, x: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(x)

    def get_config(self) -> dict[str, float]:
        return {"scale": self.scale}


def _obs_at(synthetic_lut, hyperspectral_srf, T_K: float) -> RadianceObservationModel:
    """The var3d fixture model at temperature ``T_K``."""
    return RadianceObservationModel.from_lut(
        synthetic_lut,
        srf=hyperspectral_srf,
        T_K=T_K,
        p_atm=1.0,
        path_length_cm=8.4e5,
        amf=2.0,
        vmr_reference=1.9e-6,
    )


@pytest.fixture
def fresh_unhashable_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    """pipekit warns UnhashableStateWarning once per class and process; reset that."""
    from pipekit_ops.saving import _fingerprint

    monkeypatch.setattr(_fingerprint, "_WARNED", set())


@pytest.mark.parametrize(
    "make",
    [
        lambda obs: rg.ColumnEnhancement(obs_model=obs),
        lambda obs: rg.LinearTargetFromObs(obs_model=obs),
        lambda obs: rg.NonlinearTargetFromObs(obs_model=obs),
    ],
    ids=["ColumnEnhancement", "LinearTargetFromObs", "NonlinearTargetFromObs"],
)
def test_the_hash_sees_the_observation_model(
    make, synthetic_lut, hyperspectral_srf
) -> None:
    """Gate H (geostack#426): an Equinox or Operator obs_model changes the hash."""
    from pipekit_ops.testing import assert_hash_sees

    obs = _obs_at(synthetic_lut, hyperspectral_srf, 280.0)
    assert_hash_sees(
        make(obs), "obs_model", _obs_at(synthetic_lut, hyperspectral_srf, 300.0)
    )
    assert_hash_sees(make(_ScaledObs(1.0)), "obs_model", _ScaledObs(3.0))


def test_column_enhancement_without_an_obs_model_has_no_fingerprint() -> None:
    from pipekit_ops import pipeline_hash

    op = rg.ColumnEnhancement()
    assert op.fingerprint() == {}
    # no fingerprint: the hash keeps its pre-0.4.3 framing, sha256(state ‖ 0x00)
    from pipekit_ops.saving import sha256_hex, stable_json

    assert pipeline_hash(op) == sha256_hex(stable_json(op.state), b"\x00")


def test_issue_350_equinox_models_hash_apart_and_closures_warn(
    synthetic_lut, hyperspectral_srf, fresh_unhashable_warning
) -> None:
    """The reproduction of radtrax#350.

    Two forward models that give different targets gave one pipeline hash.
    With an Equinox (or Operator) model the hashes now differ; a bare
    closure has no content to digest, so pipekit warns instead.
    """
    from pipekit_ops import UnhashableStateWarning, pipeline_hash

    pre_a = rg.ColumnEnhancement(
        obs_model=_obs_at(synthetic_lut, hyperspectral_srf, 280.0)
    )
    pre_b = rg.ColumnEnhancement(
        obs_model=_obs_at(synthetic_lut, hyperspectral_srf, 300.0)
    )
    assert pipeline_hash(pre_a) != pipeline_hash(pre_b)
    assert pipeline_hash(
        rg.ColumnEnhancement(obs_model=_ScaledObs(1.0))
    ) != pipeline_hash(rg.ColumnEnhancement(obs_model=_ScaledObs(3.0)))

    def make_obs_model(scale: float):
        def obs_model(state):
            return scale * np.asarray(state)

        return obs_model

    closure = rg.ColumnEnhancement(obs_model=make_obs_model(1.0))
    assert closure.fingerprint() == {"obs_model": "unhashable:obs_model"}
    with pytest.warns(UnhashableStateWarning, match="ColumnEnhancement"):
        pipeline_hash(closure)


# ── a scene's stored background (radtrax#358) ────────────────────────────────


def _scene(n_bands: int = 5) -> np.ndarray:
    """A ``(B, 16, 18)`` radiance-like scene with two NaN pixels."""
    rng = np.random.default_rng(11)
    level = np.linspace(10.0, 14.0, n_bands)[:, None, None]
    scene = level * (1.0 + 0.02 * rng.normal(size=(n_bands, 16, 18)))
    scene[:, 0, 0] = scene[:, 7, 9] = np.nan
    return scene


#: A patch of :func:`_scene` holding one of its NaN pixels.
_PATCH = (slice(None), slice(3, 11), slice(5, 15))


def _jax_obs(x: jax.Array) -> jax.Array:
    """A traceable callable target: the band means of ``exp(-x / 10)``."""
    return jnp.exp(-0.1 * jnp.asarray(x)).mean(axis=(1, 2))


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"cov_method": "oas"},
        {"cov_method": "lowrank", "rank": 3},
        {"mean_method": "huber", "obs_model": _jax_obs},
    ],
    ids=["ledoit_wolf", "oas", "lowrank", "huber_obs_model"],
)
def test_a_patch_scored_against_its_scene_matches_the_whole_scene(kwargs) -> None:
    """The contract of radtrax#358: fit(s).transform(p) is ColumnEnhancement()(s) on p."""
    scene = _scene()
    whole = np.asarray(rg.ColumnEnhancement(**kwargs)(scene))
    fitted = rg.ColumnEnhancement(**kwargs).fit(scene)
    patch = fitted.transform(scene[_PATCH])
    expected = whole[_PATCH[1:]]
    assert np.isnan(patch[4, 4]) and np.isnan(expected[4, 4])
    scale = np.nanmax(np.abs(whole))
    np.testing.assert_allclose(patch, expected, rtol=1e-12, atol=1e-12 * scale)
    # calling the fitted operator is transform: nothing is re-estimated
    np.testing.assert_array_equal(fitted(scene[_PATCH]), patch)

    # The reason for the feature: a patch's own background scores it differently.
    own = np.asarray(rg.ColumnEnhancement(**kwargs)(scene[_PATCH]))
    finite = np.isfinite(expected)
    assert np.abs(own - expected)[finite].max() > 1e-3 * scale


def test_a_patch_of_a_geoarray_scene_keeps_its_carrier_and_fill() -> None:
    values = _scene()
    values[:, 0, 0] = values[:, 7, 9] = 12.0
    scene = toy_geoarray(values, with_fill_pixels=True)
    fitted = rg.ColumnEnhancement().fit(scene)
    patch = toy_geoarray(np.asarray(scene)[:, :8, :8])  # holds the fill pixel (0, 0)
    out = fitted(patch)
    assert isinstance(out, GeoArray) and np.isnan(out.fill_value)
    assert np.isnan(np.asarray(out)).sum() == 1 and np.isnan(np.asarray(out)[0, 0])
    expected = np.asarray(rg.ColumnEnhancement()(scene))[:8, :8]
    np.testing.assert_allclose(np.asarray(out), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cov_method", ["ledoit_wolf", "lowrank"])
def test_without_a_background_the_operator_is_unchanged(cov_method: str) -> None:
    """Bitwise today's chain, written out: EstimateMean, the estimator, MatchedFilter."""
    scene = _scene()
    mean = rg.EstimateMean(method="median")(scene)
    if cov_method == "lowrank":
        cov_op = rg.EstimateCovLowRank(mean=mean, rank=3, tikhonov=1e-3)(scene)
    else:
        cov_op = rg.EstimateCovShrunk(mean=mean, method=cov_method)(scene)
    expected = rg.MatchedFilter(mean=mean, cov_op=cov_op, target=np.ones(5))(scene)
    op = rg.ColumnEnhancement(cov_method=cov_method, rank=3)
    np.testing.assert_array_equal(op(scene), expected)


def test_fit_returns_a_new_operator_and_leaves_this_one_alone() -> None:
    op = rg.ColumnEnhancement(cov_method="oas")
    fitted = op.fit(_scene())
    assert fitted is not op and type(fitted) is rg.ColumnEnhancement
    assert op.background_ is None
    with pytest.raises(ValueError, match="holds no background"):
        op.background()
    with pytest.raises(ValueError, match="holds no background"):
        op.transform(_scene())
    bg = fitted.background()
    assert isinstance(bg, rg.Background) and bg.cov.shape == (5, 5)
    assert bg.method == {"mean_method": "median", "cov_method": "oas"}
    np.testing.assert_array_equal(bg.target, np.ones(5))
    lowrank = rg.ColumnEnhancement(cov_method="lowrank", rank=2).fit(_scene())
    assert isinstance(lowrank.background().cov, rg.LowRankCov)
    assert lowrank.background().method == {
        "mean_method": "median",
        "cov_method": "lowrank",
        "rank": 2,
        "tikhonov": 1e-3,
    }


def test_an_operator_with_a_background_estimates_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import radtrax.geo.matched_filter as mf

    scene = _scene()
    bg = rg.ColumnEnhancement(obs_model=_jax_obs).fit(scene).background()
    expected = rg.ColumnEnhancement(obs_model=_jax_obs, background=bg)(scene)

    def spy(*args, **kwargs):
        raise AssertionError("an estimator ran")

    monkeypatch.setattr(mf, "estimate_mean", spy)
    monkeypatch.setattr(mf, "_estimate_cov", spy)
    monkeypatch.setattr(mf.LinearTargetFromObs, "_apply", spy)
    with pytest.raises(AssertionError, match="an estimator ran"):
        rg.ColumnEnhancement()(scene)  # the spies are live
    op = rg.ColumnEnhancement(obs_model=_jax_obs, background=bg)
    np.testing.assert_array_equal(op(scene), expected)
    np.testing.assert_array_equal(op.transform(scene[_PATCH]), expected[_PATCH[1:]])


def test_a_patch_with_no_valid_pixel_is_all_fill() -> None:
    fitted = rg.ColumnEnhancement().fit(_scene())
    out = fitted.transform(np.full((5, 4, 4), np.nan))
    assert out.shape == (4, 4) and np.isnan(out).all()


def test_a_background_refuses_a_cube_with_other_bands() -> None:
    fitted = rg.ColumnEnhancement().fit(_scene())
    with pytest.raises(ValueError, match="the cube has 4 bands, the background 5"):
        fitted.transform(_scene(4))
    with shapes_unchecked(), pytest.raises(TypeError, match="must be a Background"):
        rg.ColumnEnhancement(background=np.zeros(3))


def _backgrounds() -> list[rg.Background]:
    rng = np.random.default_rng(5)
    dense = rg.Background(
        mean=rng.normal(size=3),
        cov=np.eye(3) + 0.1,
        target=rng.normal(size=3),
        method={"mean_method": "median", "cov_method": "ledoit_wolf"},
    )
    lowrank = rg.Background(
        mean=rng.normal(size=3),
        cov=rg.LowRankCov(
            floor=np.full(3, 1e-3),
            factors=np.array([[1.0], [0.0], [0.0]]),
            eigenvalues=np.array([2.0]),
        ),
        target=rng.normal(size=3),
        method={"cov_method": "lowrank", "rank": 1, "tikhonov": 1e-3},
    )
    floor_only = rg.ColumnEnhancement(cov_method="lowrank").fit(
        np.ones((4, 3, 3)) + np.arange(4.0)[:, None, None]
    )
    return [dense, lowrank, floor_only.background()]


@pytest.mark.parametrize(
    "bg", _backgrounds(), ids=["dense", "lowrank", "lowrank_floor_only"]
)
def test_background_save_load_round_trips_bitwise(bg: rg.Background, tmp_path) -> None:
    import io

    path = tmp_path / "background"  # written as given, no suffix added
    bg.save(path)
    assert path.exists()
    buffer = io.BytesIO()
    bg.save(buffer)
    buffer.seek(0)
    for loaded in (rg.Background.load(path), rg.Background.load(buffer)):
        assert loaded.method == bg.method
        assert loaded.digest() == bg.digest()
        for name, value in bg._arrays().items():
            stored = loaded._arrays()[name]
            assert stored.dtype == value.dtype
            assert stored.tobytes() == value.tobytes()
        np.testing.assert_array_equal(
            loaded.operator().as_matrix(), bg.operator().as_matrix()
        )


def test_background_load_refuses_another_file(tmp_path) -> None:
    path = tmp_path / "other.npz"
    np.savez(path, mean=np.zeros(3))
    with pytest.raises(ValueError, match=r"not a radtrax\.Background/1 file"):
        rg.Background.load(path)


@pytest.mark.parametrize(
    "bg", _backgrounds()[:2], ids=["dense", "lowrank"]
)
def test_background_digest_sees_every_element_and_setting(bg: rg.Background) -> None:
    import dataclasses

    digests = {bg.digest()}

    def replaced(name: str, value: np.ndarray) -> rg.Background:
        if name in ("mean", "target", "cov"):
            return dataclasses.replace(bg, **{name: value})
        field = name.removeprefix("cov_")
        return dataclasses.replace(bg, cov=dataclasses.replace(bg.cov, **{field: value}))

    for name, value in bg._arrays().items():
        for index in np.ndindex(value.shape):
            changed = np.array(value)
            changed[index] = np.nextafter(changed[index], np.inf)
            digests.add(replaced(name, changed).digest())
    n_elements = sum(value.size for value in bg._arrays().values())
    for key in bg.method:
        digests.add(dataclasses.replace(bg, method=bg.method | {key: "other"}).digest())
    digests.add(dataclasses.replace(bg, method=bg.method | {"extra": 1}).digest())
    assert len(digests) == 1 + n_elements + len(bg.method) + 1


def test_background_checks_its_shapes_and_method() -> None:
    with shapes_unchecked():
        with pytest.raises(ValueError, match="disagree"):
            rg.Background(
                mean=np.zeros(3), cov=np.eye(2), target=np.ones(3), method={}
            )
        with pytest.raises(ValueError, match="disagree"):
            rg.Background(
                mean=np.zeros(3), cov=np.eye(3), target=np.ones(2), method={}
            )
        with pytest.raises(ValueError, match="disagree"):
            rg.LowRankCov(
                floor=np.ones(3), factors=np.ones((3, 2)), eigenvalues=np.ones(1)
            )
    with pytest.raises(TypeError, match="JSON-serialisable"):
        rg.Background(
            mean=np.zeros(2), cov=np.eye(2), target=np.ones(2), method={"f": len}
        )
    mean = np.zeros(2)
    bg = rg.Background(mean=mean, cov=np.eye(2), target=np.ones(2), method={})
    assert not bg.mean.flags.writeable  # stored read-only, so the digest holds
    assert mean.flags.writeable and bg.mean is not mean  # a copy


def test_the_hash_sees_the_stored_background() -> None:
    """Gate H (geostack#426): a stored background is in the fingerprint."""
    from pipekit_ops import pipeline_hash
    from pipekit_ops.testing import assert_hash_sees

    dense, lowrank, _ = _backgrounds()
    op = rg.ColumnEnhancement(background=dense)
    assert op.fingerprint() == {"background": dense.digest()}
    assert_hash_sees(op, "background_", lowrank)
    assert pipeline_hash(op) != pipeline_hash(rg.ColumnEnhancement())
    # with an obs_model too, both digests
    both = rg.ColumnEnhancement(obs_model=_ScaledObs(1.0), background=dense)
    assert set(both.fingerprint()) == {"obs_model", "background"}
    assert_hash_sees(both, "background_", lowrank)
    # without a background, the config holds no background key at all
    assert "background" not in rg.ColumnEnhancement().get_config()


def test_a_stored_background_refuses_a_config_reload() -> None:
    op = rg.ColumnEnhancement(background=_backgrounds()[0])
    assert op.get_config()["background"] == {"digest": op.background().digest()}
    with shapes_unchecked(), pytest.raises(TypeError, match="config summary"):
        Operator.from_state(json.loads(json.dumps(op.state)))
