"""The ``Instrument`` protocol and a band instrument with a spectral shift.

An instrument turns radiance on the model's wavenumber grid into what the
sensor records per band (*radtrax · 3*). v0's instrument integrates over
each band's spectral response and lets the wavenumber scale shift:

.. math::
    y_b = \\sum_g f_{bg}\\, L(ν_g + δ),

with ``f`` the row-normalised response matrix ``(B, G)``, ``L`` the
radiance ``(G,)`` and ``δ`` the spectral shift [cm⁻¹]: a positive ``δ``
moves every band's response to higher wavenumber (shorter wavelength). A
uniform shift in wavenumber is not one in wavelength (δλ = −λ² δν / 10⁷):
across 1600–2500 nm the same δν moves the bands by amounts 2.4 times apart,
so a calibration given per nm converts band by band.

``L(ν + δ)`` is linear interpolation on the grid, so ``y`` is piecewise
linear in ``δ`` with kinks at multiples of the grid step; on a node the
derivative is the slope of the segment above it. On a 0.01 cm⁻¹ grid that
derivative is within 0.2 % of an analytically shifted SRF's and a
Gauss–Newton step from ``δ = 0`` converges; ``∂²y/∂δ²`` is zero, so a
method that needs the curvature in ``δ`` needs the analytic shift. Beyond
the grid's ends the radiance is held at its edge value, so keep each band's
response well inside the grid. A changing FWHM and the PSF and GSD of
:mod:`radtrax.instrument.psf` join it in v1 of the roadmap.

The response matrix comes from the NumPy
:class:`~radtrax.instrument.SpectralResponseFunction` (exact Gaussian FWHM,
trapezoidal weights) through :meth:`BandInstrument.from_srf`, so both
integrate a band the same way; this module only moves it onto the gradient
path. Ported from the radtrax · 3 design notebook's ``Instrument``.

:class:`GaussianInstrument` (radtrax#96) builds the same Gaussian bands in
JAX from their centres and FWHM in nm, and shifts the response rather than
the spectrum:

.. math::
    y_b = \\frac{\\sum_g w_g\\, f_b(ν_g)\\, L(ν_g)}{\\sum_g w_g\\, f_b(ν_g)},\\qquad
    f_b(ν) = \\exp\\Big(-\\frac{(10^7/(ν - δ) - δ_λ - c_b)^2}{2σ_b^2}\\Big),

with ``w`` the trapezoidal weights on the wavelengths ``10⁷/ν``, ``c_b`` the
centre, ``σ_b`` the FWHM over ``2√(2 ln 2)``, and a shift ``δ`` in cm⁻¹ or
``δ_λ`` in nm. At zero shift it is ``BandInstrument.from_srf`` of the same
bands; ``y`` is smooth in both shifts and in the FWHM, so ``∂²y/∂δ²`` is
the band's curvature, not zero, and a calibration per nm needs no
conversion.

Shapes: ``G`` wavenumbers, ``B`` bands.
"""

from __future__ import annotations

import abc
import typing

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, ArrayLike, Float
from radiomax.radiometry import (
    CompactResponse,
    apply_response,
    apply_response_adjoint,
    compact_response,
    gaussian_response,
    sampled_response_matrix,
)
from radiomax.thermal import to_per_um

from radtrax.exceptions import GridError, ParameterError, ShapeError
from radtrax.instrument.srf import SpectralResponseFunction


__all__ = ["BandInstrument", "GaussianInstrument", "Instrument"]


class Instrument(eqx.Module):
    """Protocol: radiance on a wavenumber grid in, one value per band out.

    An abstract Equinox module, so ``filter_jit`` compiles each concrete
    instrument and a forward model can hold any of them.

    The contract: an instrument is linear in radiance, ``y = A L`` with
    ``A`` its response matrix ``(B, G)`` (:meth:`response_matrix`), so
    ``I(a L₁ + b L₂) = a I(L₁) + b I(L₂)``. Its parameters (a shift, a FWHM)
    may enter ``A`` non-linearly. Band brightness temperature and NEΔT
    (:mod:`radtrax.radiometry.brightness`) rely on it.

    Attributes:
        nu_cm: The wavenumber grid the instrument reads [cm⁻¹], ``(G,)``.
    """

    nu_cm: eqx.AbstractVar[Float[Array, " G"]]

    @abc.abstractmethod
    def __call__(self, radiance: Float[ArrayLike, " G"]) -> Float[Array, " B"]:
        """Band values ``(B,)`` from radiance on :attr:`nu_cm`, ``(G,)``."""

    def response_matrix(self) -> Float[Array, "B G"]:
        """The response matrix ``A = ∂y/∂L``, ``(B, G)``.

        By default ``jax.jacrev`` of the call at zero radiance (``B``
        reverse passes, exact for a linear instrument); an instrument that
        holds ``A`` in closed form overrides it.
        """
        return jax.jacrev(self.__call__)(jnp.zeros_like(self.nu_cm))


class BandInstrument(Instrument):
    """Band integration with a spectral shift, ``y_b = Σ_g f_bg L(ν_g + δ)``.

    On a fine grid a narrow band touches a few per cent of the nodes, so
    :meth:`from_srf` keeps such a response in radiomax's compact form
    (``radiomax.radiometry.compact_response``): each band's nonzero weights
    and their nodes, a ``CompactResponse``. A compact instrument stores only
    that form, never the dense ``(B, G)`` matrix; the call and
    :meth:`adjoint` apply it as gathers of ``K`` nodes per band, and
    :attr:`response` builds the dense matrix on demand. A dense instrument
    stores its matrix, a differentiable leaf, as before.

    A compact instrument's tables are fixed: they are stored as float arrays
    (the node and band indices too, exact up to 2⁵³) and read through
    ``jax.lax.stop_gradient``, so ``jax.grad`` and ``eqx.filter_grad`` over
    the instrument give them a zero gradient, an optimiser step leaves them
    as they were, and the call and :meth:`adjoint` stay transposes of each
    other. Only ``shift_cm`` (and a dense instrument's ``response``) is
    differentiable. Its ``response`` is derived and cannot be replaced with
    ``eqx.tree_at``; build a dense instrument (``compact=False``) for that.

    Attributes:
        nu_cm: Wavenumber grid [cm⁻¹], strictly increasing, ``(G,)``.
        response: Spectral response per band on ``nu_cm``, each row summing
            to 1, ``(B, G)``: the stored leaf of a dense instrument, built
            from ``compact`` for a compact one.
        shift_cm: Spectral shift ``δ`` [cm⁻¹], a differentiable leaf.
        band_names: One label per band.
        compact: The response as radiomax's ``CompactResponse`` with integer
            index tables, outside the gradient, or ``None`` for a dense
            instrument.

    Examples:
        >>> import jax.numpy as jnp
        >>> instrument = BandInstrument(
        ...     jnp.array([4300.0, 4300.1, 4300.2]),
        ...     jnp.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]),
        ... )
        >>> [float(y) for y in instrument(jnp.array([1.0, 2.0, 4.0]))]
        [1.5, 3.0]
    """

    nu_cm: Float[Array, " G"]
    _response: Float[Array, "B G"] | None
    shift_cm: Float[Array, ""]
    band_names: tuple[str, ...] = eqx.field(static=True)
    _tables: CompactResponse | None

    def __init__(
        self,
        nu_cm: Float[ArrayLike, " G"],
        response: Float[ArrayLike, "B G"] | CompactResponse,
        shift_cm: Float[ArrayLike, ""] = 0.0,
        band_names: tuple[str, ...] | None = None,
    ) -> None:
        self.nu_cm = jnp.asarray(nu_cm, dtype=float)
        if isinstance(response, CompactResponse):
            self._response = None
            # Float JAX arrays, indices too: leaves under filter_jit, and
            # jax.grad accepts every leaf (it rejects integer ones).
            self._tables = jax.tree.map(
                lambda table: jnp.asarray(table, dtype=float), response
            )
            n_bands = int(self._tables.weights.shape[0])
        else:
            self._response = jnp.asarray(response, dtype=float)
            self._tables = None
            n_bands = self._response.shape[0] if self._response.ndim == 2 else 0
        self.shift_cm = jnp.asarray(shift_cm, dtype=float)
        self.band_names = (
            tuple(f"B{b}" for b in range(n_bands))
            if band_names is None
            else tuple(band_names)
        )

    def __check_init__(self) -> None:
        if self.nu_cm.ndim != 1:
            raise ShapeError(
                f"BandInstrument: nu_cm must be (G,), got {self.nu_cm.shape}."
            )
        _check_increasing(self.nu_cm, "BandInstrument")
        shape = (
            (self._tables.weights.shape[0], self._tables.column_weights.shape[0])
            if self._tables is not None
            else self.response.shape
        )
        if len(shape) != 2 or shape[1] != self.nu_cm.shape[0]:
            raise ShapeError(
                f"BandInstrument: response must be (B, G) with G = "
                f"{self.nu_cm.shape[0]}, got {shape}."
            )
        if len(self.band_names) != shape[0]:
            raise ShapeError(
                f"BandInstrument: {len(self.band_names)} band names for "
                f"{shape[0]} bands."
            )
        if self.shift_cm.ndim != 0:
            raise ShapeError(
                f"BandInstrument: shift_cm must be a scalar, got {self.shift_cm.shape}."
            )

    @property
    def n_bands(self) -> int:
        """Number of bands ``B``."""
        return len(self.band_names)

    @property
    def compact(self) -> CompactResponse | None:
        """The compact response, its tables fixed, or ``None`` when dense."""
        if self._tables is None:
            return None
        t = jax.lax.stop_gradient(self._tables)
        index = jnp.int32  # node and band numbers, G and B far below 2³¹
        return CompactResponse(
            indices=t.indices.astype(index),
            weights=t.weights,
            dense_rows=t.dense_rows,
            dense_bands=t.dense_bands.astype(index),
            column_bands=t.column_bands.astype(index),
            column_weights=t.column_weights,
        )

    @property
    # Unchecked at run time: eqx.tree_at reads this property with a placeholder
    # in place of the stored leaf.
    @typing.no_type_check
    def response(self) -> Float[Array, "B G"]:
        """The response ``(B, G)``: the stored leaf, or built from ``compact``.

        A compact instrument builds it on every access, ``B × G`` numbers, so
        code that needs only the band count reads :attr:`n_bands`. It is
        derived, not stored, so ``eqx.tree_at`` cannot replace it.

        Raises:
            ParameterError: If ``eqx.tree_at`` targets a compact instrument's
                response.
        """
        if self._response is not None:
            return self._response
        assert self._tables is not None
        if not isinstance(self._tables.weights, jax.Array):
            # eqx.tree_at reads the property with placeholders for the leaves
            raise ParameterError(
                "BandInstrument: a compact instrument's response is derived from "
                "its compact tables and cannot be replaced; build the instrument "
                "with compact=False to set or differentiate its response."
            )
        # row b of A is Aᵀ e_b
        return apply_response_adjoint(self.compact, jnp.eye(self.n_bands))

    def _shifted(self, radiance: Float[ArrayLike, " G"]) -> Float[Array, " G"]:
        """``L(ν_g + δ)``, linear on the grid, edge values beyond it."""
        # On ν − ν₀, so δ is resolved to its own precision, not to ν's ulp
        # (4.9e-4 cm⁻¹ at 4300 cm⁻¹ in float32).
        rel = self.nu_cm - self.nu_cm[0]
        return jnp.interp(rel + self.shift_cm, rel, radiance)

    def __call__(self, radiance: Float[ArrayLike, " G"]) -> Float[Array, " B"]:
        shifted = self._shifted(radiance)  # L(ν_g + δ)                      (G,)
        compact = self.compact
        if compact is not None:
            # y_b = Σ_k w_bk L(ν_{i_bk} + δ), a gather of K nodes per band  (B,)
            return apply_response(compact, shifted)
        # y_b = Σ_g f_bg L(ν_g + δ)                                         (B,)
        return self.response @ shifted

    def adjoint(self, bands: Float[ArrayLike, " B"]) -> Float[Array, " G"]:
        """The adjoint of the call, ``Sᵀ Aᵀ y``, from bands back to the grid.

        ``A`` is the response (compact or dense) and ``S`` the shift's
        interpolation, transposed by ``jax.linear_transpose``. It is the
        transpose, which gradients of a misfit need, and not an inverse:
        ``⟨I(L), y⟩ = ⟨L, I*(y)⟩``.

        Args:
            bands: ``y``, one value per band, ``(B,)``.

        Returns:
            ``Sᵀ Aᵀ y`` on :attr:`nu_cm`, ``(G,)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> instrument = BandInstrument(
            ...     jnp.array([4300.0, 4300.1, 4300.2]),
            ...     jnp.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]),
            ... )
            >>> [float(g) for g in instrument.adjoint(jnp.array([2.0, 4.0]))]
            [1.0, 3.0, 2.0]
        """
        y = jnp.asarray(bands, dtype=self.nu_cm.dtype)
        compact = self.compact
        if compact is not None:
            g = apply_response_adjoint(compact, y)  # Aᵀ y                 (G,)
        else:
            g = y @ self.response
        (transposed,) = jax.linear_transpose(self._shifted, self.nu_cm)(g)
        return transposed

    @classmethod
    def from_srf(
        cls,
        srf: SpectralResponseFunction,
        nu_cm: Float[ArrayLike, " G"],
        *,
        shift_cm: Float[ArrayLike, ""] = 0.0,
        per_um: bool = False,
        compact: bool | None = None,
        threshold: float = 1e-6,
    ) -> BandInstrument:
        """From a :class:`~radtrax.instrument.SpectralResponseFunction` built
        on the wavelengths of ``nu_cm``.

        ``srf.wavelengths_hr_nm`` must be ``1e7 / nu_cm`` in ascending
        order (``nu_cm`` reversed), so the response is the SRF's own matrix,
        its columns reversed onto the wavenumber grid.

        With ``per_um=True`` the instrument takes radiance per cm⁻¹ and
        returns the band average per µm, which is what a thermal Level-1
        product reports (Landsat TIRS, ECOSTRESS). The SRF's rows ``w`` are
        weights in wavelength (``R Δλ``, summing to 1), so the band average
        of $L_\\lambda = L_{\\tilde\\nu} \\tilde\\nu^2 / 10^4$ is

        $$
        \\bar L_{\\lambda,b} = \\frac{\\int R_b L_\\lambda \\, d\\lambda}{\\int R_b \\, d\\lambda}
            = \\sum_g w_{bg} \\frac{\\tilde\\nu_g^2}{10^4} L_{\\tilde\\nu}(\\tilde\\nu_g),
        $$

        and the factor is folded into the response,
        $f_{bg} = w_{bg} \\tilde\\nu_g^2 / 10^4$, whose rows then sum to the
        band's mean of $\\tilde\\nu^2 / 10^4$ (about 84 at 10.9 µm), not to 1.
        Averaging $L_{\\tilde\\nu}$ with ``w`` and converting afterwards is not
        the same: across a 0.9 µm band at 10.9 µm, $\\tilde\\nu^2$ changes by
        about ±8 %. The factor is taken at the unshifted grid, so a shift
        $\\delta$ adds a relative error of about $2\\delta/\\tilde\\nu$
        (2e-4 for 0.1 cm⁻¹ at 900 cm⁻¹).

        The response is kept compact (``radiomax.radiometry.compact_response``),
        and only compact, when that stores fewer than half the entries of the
        dense matrix, which a narrow band on a fine grid does. Each band drops
        the weights under ``τ`` of its peak (``threshold``, 1e-6 by default),
        a share ``ε`` of its response, and is renormalised, so a band value
        moves by at most ``ε (max L − min L)`` over the band's support; for a
        Gaussian band at 1e-6, ``ε`` is about 1e-7. At ``threshold = 0`` the
        compact values are the dense ones to rounding. The compact form
        renormalises each row to sum to 1, so with ``per_um=True``, whose rows
        do not, the instrument stays dense and keeps every weight.

        Args:
            srf: The SRF, on ``wavelengths_hr_nm = 1e7 / nu_cm[::-1]``.
            nu_cm: Wavenumber grid [cm⁻¹], strictly increasing, ``(G,)``.
            shift_cm: Spectral shift ``δ`` [cm⁻¹].
            per_um: Return band radiance per µm [W m⁻² sr⁻¹ µm⁻¹] from
                radiance per cm⁻¹ [W m⁻² sr⁻¹ (cm⁻¹)⁻¹]; otherwise the band
                average is in the input's units.
            compact: ``None`` keeps the compact form when it stores under half
                the dense entries, ``True`` always and ``False`` never (a dense,
                differentiable ``response``).
            threshold: ``τ``, the share of each band's peak below which a
                weight is dropped from the compact form; 0 keeps every nonzero.
                It does not apply to a dense instrument.

        Returns:
            The instrument, ``(G,) → (B,)``.

        Raises:
            ValueError: If the SRF is on a different grid.
            ParameterError: If ``compact=True`` with ``per_um=True``.

        Examples:
            A flat spectrum per µm, $L_{\\tilde\\nu} = c \\cdot 10^4 / \\tilde\\nu^2$,
            reads ``c`` in every band:

            >>> import numpy as np
            >>> from radtrax.instrument import SpectralResponseFunction
            >>> nu = np.linspace(800.0, 1000.0, 2001)
            >>> srf = SpectralResponseFunction(
            ...     wavelengths_hr_nm=1e7 / nu[::-1],
            ...     band_centers_nm=np.array([10900.0, 11500.0]),
            ...     band_widths_nm=np.array([900.0, 900.0]),
            ...     band_names=("B10", "B11"),
            ... )
            >>> band = BandInstrument.from_srf(srf, nu, per_um=True)
            >>> [round(float(y), 12) for y in band(7.5 * 1e4 / nu**2)]
            [7.5, 7.5]
        """
        nu = np.asarray(nu_cm, dtype=float)
        expected_nm = 1e7 / nu[::-1]
        if srf.wavelengths_hr_nm.shape != expected_nm.shape or not np.allclose(
            srf.wavelengths_hr_nm, expected_nm, rtol=1e-12, atol=0.0
        ):
            raise GridError(
                "BandInstrument.from_srf: build the SRF on wavelengths_hr_nm = "
                "1e7 / nu_cm[::-1] (the wavenumber grid in ascending wavelength)."
            )
        response = srf.matrix[:, ::-1]  # (B, G), rows summing to 1
        if per_um:  # f_bg = w_bg ν_g² / 10⁴, so y_b = Σ_g w_bg L_λ(ν_g)
            if compact:
                raise ParameterError(
                    "BandInstrument.from_srf: per_um=True keeps a dense response; "
                    "its rows do not sum to 1, which the compact form requires."
                )
            response = np.asarray(to_per_um(response, nu))
        elif compact is not False:
            kept = _compact_response(response, threshold, always=bool(compact))
            if kept is not None:
                return cls(nu, kept, shift_cm, srf.band_names)
        return cls(nu, response, shift_cm, srf.band_names)


class GaussianInstrument(Instrument):
    """Gaussian bands built in JAX, shifted analytically in cm⁻¹ or in nm.

    ``y_b`` is the trapezoidal average of the radiance over band ``b``'s
    response ``f_b(ν) = exp(−(10⁷/(ν − δ) − δ_λ − c_b)² / 2σ_b²)``; see the
    module docstring. Keep each band's response inside the grid: a band
    shifted off it raises ``equinox.EquinoxRuntimeError`` (a ``RuntimeError``).

    Attributes:
        nu_cm: Wavenumber grid [cm⁻¹], strictly increasing, ``(G,)``.
        center_nm: Band centres [nm], ``(B,)``.
        fwhm_nm: Band FWHM [nm], ``(B,)``, a differentiable leaf.
        shift_cm: Spectral shift ``δ`` [cm⁻¹]; positive moves the bands to
            higher wavenumber, as in :class:`BandInstrument`.
        shift_nm: Spectral shift ``δ_λ`` [nm]; positive moves the bands to
            longer wavelength.
        band_names: One label per band.

    Examples:
        >>> import jax.numpy as jnp
        >>> nu = jnp.linspace(4250.0, 4350.0, 1001)
        >>> instrument = GaussianInstrument(
        ...     nu, jnp.array([2325.0]), jnp.array([8.5])
        ... )
        >>> round(float(instrument(jnp.ones(1001))[0]), 12)  # a flat spectrum
        1.0
    """

    nu_cm: Float[Array, " G"]
    center_nm: Float[Array, " B"]
    fwhm_nm: Float[Array, " B"]
    shift_cm: Float[Array, ""]
    shift_nm: Float[Array, ""]
    band_names: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        nu_cm: Float[ArrayLike, " G"],
        center_nm: Float[ArrayLike, " B"],
        fwhm_nm: Float[ArrayLike, " B"],
        *,
        shift_cm: Float[ArrayLike, ""] = 0.0,
        shift_nm: Float[ArrayLike, ""] = 0.0,
        band_names: tuple[str, ...] | None = None,
    ) -> None:
        self.nu_cm = jnp.asarray(nu_cm, dtype=float)
        self.center_nm = jnp.asarray(center_nm, dtype=float)
        self.fwhm_nm = jnp.asarray(fwhm_nm, dtype=float)
        self.shift_cm = jnp.asarray(shift_cm, dtype=float)
        self.shift_nm = jnp.asarray(shift_nm, dtype=float)
        n_bands = self.center_nm.shape[0] if self.center_nm.ndim == 1 else 0
        self.band_names = (
            tuple(f"B{b}" for b in range(n_bands))
            if band_names is None
            else tuple(band_names)
        )

    def __check_init__(self) -> None:
        if self.nu_cm.ndim != 1:
            raise ShapeError(
                f"GaussianInstrument: nu_cm must be (G,), got {self.nu_cm.shape}."
            )
        _check_increasing(self.nu_cm, "GaussianInstrument")
        if self.center_nm.ndim != 1 or self.fwhm_nm.shape != self.center_nm.shape:
            raise ShapeError(
                "GaussianInstrument: center_nm and fwhm_nm must be (B,) alike, got "
                f"{self.center_nm.shape} and {self.fwhm_nm.shape}."
            )
        if len(self.band_names) != self.center_nm.shape[0]:
            raise ShapeError(
                f"GaussianInstrument: {len(self.band_names)} band names for "
                f"{self.center_nm.shape[0]} bands."
            )
        if self.shift_cm.ndim != 0 or self.shift_nm.ndim != 0:
            raise ShapeError(
                "GaussianInstrument: shift_cm and shift_nm must be scalars."
            )

    @property
    def n_bands(self) -> int:
        """Number of bands ``B``."""
        return int(self.center_nm.shape[0])

    def response(self) -> Float[Array, "B G"]:
        """The shifted, trapezoid-weighted response, each row summing to 1, ``(B, G)``."""
        wavelength_nm = 1e7 / (self.nu_cm - self.shift_cm) - self.shift_nm  # (G,)
        f = gaussian_response(wavelength_nm, self.center_nm, self.fwhm_nm)  # (B, G)
        # Trapezoidal weights on the (unshifted) wavelengths, as the NumPy SRF.
        matrix = sampled_response_matrix(f, 1e7 / self.nu_cm)
        # A band shifted off the grid has no response left and is a row of NaN:
        # fail loudly (also under jit), as the NumPy SRF does.
        return eqx.error_if(
            matrix,
            jnp.any(jnp.isnan(matrix)),
            "GaussianInstrument: a band has no response on the grid.",
        )

    def __call__(self, radiance: Float[ArrayLike, " G"]) -> Float[Array, " B"]:
        return self.response() @ jnp.asarray(radiance)

    def response_matrix(self) -> Float[Array, "B G"]:
        """The response matrix ``A = ∂y/∂L``, ``(B, G)``: :meth:`response`."""
        return self.response()

    @classmethod
    def from_srf(
        cls,
        srf: SpectralResponseFunction,
        nu_cm: Float[ArrayLike, " G"],
        *,
        shift_cm: Float[ArrayLike, ""] = 0.0,
        shift_nm: Float[ArrayLike, ""] = 0.0,
    ) -> GaussianInstrument:
        """The bands of a Gaussian :class:`~radtrax.instrument.SpectralResponseFunction`.

        Raises:
            ParameterError: If the SRF's bands are not Gaussian.
        """
        if srf.srf_type != "gaussian":
            raise ParameterError(
                f"GaussianInstrument.from_srf: the SRF must be Gaussian, got {srf.srf_type!r}."
            )
        return cls(
            nu_cm,
            srf.band_centers_nm,
            srf.band_widths_nm,
            shift_cm=shift_cm,
            shift_nm=shift_nm,
            band_names=srf.band_names,
        )


def _compact_response(
    response: Float[np.ndarray, "B G"], threshold: float, *, always: bool
) -> CompactResponse | None:
    """radiomax's compact form, when it stores under half the dense entries."""
    kept = compact_response(response, threshold=threshold)
    # weights by band and by node, and the rows kept dense
    stored = kept.weights.size + kept.column_weights.size + kept.dense_rows.size
    return kept if always or stored < response.size / 2 else None


def _check_increasing(nu_cm: Float[Array, " G"], name: str) -> None:
    """Fail fast on a concrete grid that is not strictly increasing."""
    try:
        ok = bool(jnp.all(jnp.diff(nu_cm) > 0))
    except (jax.errors.TracerBoolConversionError, jax.errors.ConcretizationTypeError):
        return
    if not ok:
        raise GridError(f"{name}: nu_cm must be strictly increasing.")
