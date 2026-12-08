# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""One-peak fits of Q profiles and lattice strain, derived from fitOneQhist in EnergyScansN.ipf."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real
import json

import numpy as np
from scipy.optimize import least_squares
from scipy.special import voigt_profile

from lauelab.indexing import InputError

from ._core import _json_text, _number

SHAPES = ("lorentzian", "gaussian", "voigt")
STATUSES = ("fitted", "no_peak", "too_few_points", "failed")
_GAUSS_FWHM = 2*np.sqrt(2*np.log(2))
_FLOAT_FIELDS = (
    "center_nm_inv", "center_error_nm_inv", "fwhm_nm_inv", "fwhm_error_nm_inv",
    "gaussian_fwhm_nm_inv", "lorentzian_fwhm_nm_inv", "amplitude", "amplitude_error",
    "background", "background_error", "area", "area_error", "rms_residual",
    "delta_q_nm_inv", "strain", "strain_error",
)
_PARAMETERS = {"lorentzian": 4, "gaussian": 4, "voigt": 5}


@dataclass(frozen=True, init=False)
class QPeakFits:
    """One fitted peak per profile, with derived widths, area and strain.

    Every array has the leading shape of the fitted intensity, ``intensity.shape[:-1]``;
    ``window_nm_inv`` has one more axis of length two. Units: Q quantities in
    1/nm including 2π; ``amplitude``, ``background`` and ``rms_residual`` in
    the intensity units; ``area`` in intensity units × 1/nm; strain
    dimensionless.

    Attributes
    ----------
    status : numpy.ndarray of str
        ``"fitted"``, ``"no_peak"`` (no eligible maximum or half-maximum
        window, or a fitted amplitude that is not positive),
        ``"too_few_points"`` or ``"failed"`` (the optimizer failed, a value is
        not finite, or the center is outside the fitted points). ``"fitted"``
        is not a significance test: noise can be fitted, so compare
        ``amplitude`` with ``amplitude_error``. Values of unfitted profiles
        are NaN.
    errors_valid : numpy.ndarray of bool
        Standard errors are available: positive residual degrees of freedom,
        a full-rank Jacobian and no width at its lower bound. Otherwise the
        ``*_error`` values are NaN while fitted values remain.
    center_nm_inv, fwhm_nm_inv, amplitude, background, area
        Peak center, full width at half maximum, height above background at
        the center, constant background, and integral above background.
    gaussian_fwhm_nm_inv, lorentzian_fwhm_nm_inv
        Widths of the Gaussian and Lorentzian components (zero for the
        absent component of a pure shape).
    *_error
        Standard errors from the fit residuals, not calibrated uncertainties.
    window_nm_inv, n_points, rms_residual
        Q range of the fitted points, their number, and the root-mean-square residual.
    delta_q_nm_inv, strain, strain_error
        With ``d0_nm``: ``center - q0``, ``q0/center - 1 = d/d0 - 1`` and its
        standard error ``q0 * center_error / center**2``; NaN otherwise.
    q0_nm_inv : float
        ``2π/d0`` or NaN.
    """

    status: np.ndarray
    errors_valid: np.ndarray
    center_nm_inv: np.ndarray
    center_error_nm_inv: np.ndarray
    fwhm_nm_inv: np.ndarray
    fwhm_error_nm_inv: np.ndarray
    gaussian_fwhm_nm_inv: np.ndarray
    lorentzian_fwhm_nm_inv: np.ndarray
    amplitude: np.ndarray
    amplitude_error: np.ndarray
    background: np.ndarray
    background_error: np.ndarray
    area: np.ndarray
    area_error: np.ndarray
    window_nm_inv: np.ndarray
    n_points: np.ndarray
    rms_residual: np.ndarray
    delta_q_nm_inv: np.ndarray
    strain: np.ndarray
    strain_error: np.ndarray
    q0_nm_inv: float
    _settings_json: str = field(repr=False)

    def __init__(self, arrays, q0_nm_inv, settings):
        expected = {"status", "errors_valid", "window_nm_inv", "n_points", *_FLOAT_FIELDS}
        if set(arrays) != expected:
            raise InputError(f"arrays must contain exactly {sorted(expected)}")
        for name, values in arrays.items():
            values = np.array(values, copy=True)
            values.setflags(write=False)
            object.__setattr__(self, name, values)
        object.__setattr__(self, "q0_nm_inv", float(q0_nm_inv))
        object.__setattr__(self, "_settings_json", _json_text(settings))

    @property
    def success(self) -> np.ndarray:
        """Return whether each profile was fitted (``status == "fitted"``)."""
        return self.status == "fitted"

    @property
    def settings(self) -> dict:
        """Return a fresh copy of the fit settings (line shape, window rule and reference spacing)."""
        return json.loads(self._settings_json)


def _half_maximum_window(y):
    """Igor getPercentOfPeak(fraction=0.5, minWid=5) on the original indices; None if no peak."""
    last = len(y)-1
    imax = int(np.nanargmax(y))
    if not 1 < imax < last-1:
        return None
    ymax, ymin = float(np.nanmax(y)), float(np.nanmin(y))
    half = 0.5*(ymax+max(ymin, 0.0))
    if not half < ymax:
        return None
    lo = imax
    while lo > 0 and not y[lo] < half:     # NaN compares False and is passed over, as in Igor
        lo -= 1
    hi = imax
    while hi < last and not y[hi] < half:
        hi += 1
    if last < 5:
        return None
    while hi-lo < 5:
        lo, hi = max(0, lo-1), min(last, hi+1)
    return lo, hi


def _model(shape, u, p):
    if shape == "lorentzian":
        b, a, c, gamma = p
        return b + a*gamma**2/((u-c)**2+gamma**2)
    if shape == "gaussian":
        b, a, c, sigma = p
        return b + a*np.exp(-0.5*((u-c)/sigma)**2)
    b, a, c, sigma, gamma = p
    return b + a*voigt_profile(u-c, sigma, gamma)/voigt_profile(0.0, sigma, gamma)


def _derived(shape, p):
    """Return center, fwhm, gaussian fwhm, lorentzian fwhm, amplitude, background, area."""
    if shape == "lorentzian":
        b, a, c, gamma = p
        fg, fl, area = 0.0, 2*gamma, np.pi*a*gamma
    elif shape == "gaussian":
        b, a, c, sigma = p
        fg, fl, area = _GAUSS_FWHM*sigma, 0.0, a*sigma*np.sqrt(2*np.pi)
    else:
        b, a, c, sigma, gamma = p
        fg, fl, area = _GAUSS_FWHM*sigma, 2*gamma, a/voigt_profile(0.0, sigma, gamma)
    # Olivero & Longbothum (1977), 0.02 % for the Voigt; exact for the pure shapes.
    fwhm = fl if fg == 0 else fg if fl == 0 else 0.5346*fl + np.sqrt(0.2166*fl**2 + fg**2)
    return np.array([c, fwhm, fg, fl, a, b, area])


def _fit(shape, u, v, start, lower):
    start = np.where(start > lower, start, 2*lower)  # strictly inside the bounds
    return least_squares(lambda p: _model(shape, u, p)-v, start, bounds=(lower, np.inf),
                         method="trf", x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)


def _one(q, y, shape, window, n_parameters):
    """Fit one profile; return (status, physical parameters, covariance or None, window, n, rms)."""
    finite = np.isfinite(y)
    if finite.sum() < 6:
        return "too_few_points", None
    if window is None:
        selected = _half_maximum_window(y)
        if selected is None:
            return "no_peak", None
        index = np.arange(selected[0], selected[1]+1)
    else:
        index = np.flatnonzero((q >= window[0]) & (q <= window[1]))
    index = index[finite[index]]
    if len(index) < max(5, n_parameters):
        return "too_few_points", None
    x, w = q[index], y[index]
    # Fit in coordinates scaled to the window and the intensity range; the
    # transformation back to physical units is linear and exact.
    x_mid, span = 0.5*(x[0]+x[-1]), x[-1]-x[0]
    y_off, y_scale = float(w.min()), float(w.max()-w.min()) or 1.0
    u, v = (x-x_mid)/span, (w-y_off)/y_scale
    c0 = u[int(np.argmax(v))]
    width = 0.25
    tiny = 1e-9
    if shape == "voigt":
        gauss = _fit("gaussian", u, v, np.array([0.0, 1.0, c0, width/1.1774]), np.array([-np.inf, -np.inf, -np.inf, tiny]))
        b, a, c, sigma = gauss.x if gauss.success else (0.0, 1.0, c0, width/1.1774)
        start = np.array([b, a, c, sigma, 0.02*sigma])
        lower = np.array([-np.inf, -np.inf, -np.inf, tiny, tiny])
    else:
        start = np.array([0.0, 1.0, c0, width])
        lower = np.array([-np.inf, -np.inf, -np.inf, tiny])
    try:
        result = _fit(shape, u, v, start, lower)
    except (ValueError, FloatingPointError):
        return "failed", None
    p = result.x
    if not result.success or not np.isfinite(p).all():
        return "failed", None
    scale = np.array([y_scale, y_scale, span, span] + ([span] if shape == "voigt" else []))
    offset = np.array([y_off, 0.0, x_mid, 0.0] + ([0.0] if shape == "voigt" else []))
    physical = offset + scale*p
    center = physical[2]
    if not (x[0] <= center <= x[-1]) or center <= 0:
        return "failed", None
    if physical[1] <= 0:  # a dip or a flat line, not a peak
        return "no_peak", None
    residual = result.fun*y_scale
    dof = len(index)-n_parameters
    covariance = None
    at_bound = bool(np.any(result.active_mask != 0))
    jacobian = result.jac
    if dof > 0 and not at_bound and np.linalg.matrix_rank(jacobian) == n_parameters:
        normal = jacobian.T @ jacobian
        try:
            scaled = np.linalg.inv(normal)*(float(result.fun @ result.fun)/dof)
            covariance = scaled*np.outer(scale, scale)
        except np.linalg.LinAlgError:
            covariance = None
        if covariance is not None and not (np.isfinite(covariance).all() and (np.diag(covariance) >= 0).all()):
            covariance = None
    rms = float(np.sqrt(np.mean(residual**2)))
    return "fitted", (physical, covariance, (float(x[0]), float(x[-1])), len(index), rms)


def _propagate(shape, physical, covariance):
    """Standard errors of the derived values by linear propagation with the full covariance."""
    base = _derived(shape, physical)
    gradient = np.empty((len(base), len(physical)))
    for k in range(len(physical)):
        h = 1e-6*max(abs(physical[k]), np.sqrt(abs(covariance[k, k])), 1e-12)
        up, down = physical.copy(), physical.copy()
        up[k] += h
        down[k] -= h
        gradient[:, k] = (_derived(shape, up)-_derived(shape, down))/(2*h)
    variance = np.einsum("ij,jk,ik->i", gradient, covariance, gradient)
    return np.sqrt(np.where(variance >= 0, variance, np.nan))


def fit_q_peaks(q_nm_inv, intensity, *, shape="lorentzian", window=None, d0_nm=None) -> QPeakFits:
    """Fit one peak and a constant background to each Q profile.

    Parameters
    ----------
    q_nm_inv : numpy.ndarray
        Finite, strictly increasing Q values in 1/nm, shape ``(n_q,)``, for
        example ``QDistribution.q_nm_inv`` or ``QScan.q_nm_inv``.
    intensity : numpy.ndarray
        Profiles with shape ``(..., n_q)``, for example
        ``QScan.intensity_mean``. NaN values are not fitted.
    shape : str
        ``"lorentzian"`` (the Igor default), ``"gaussian"`` or ``"voigt"``.
    window : tuple of float or None
        ``(q_lo, q_hi)`` in 1/nm, the same for every profile; None selects
        each profile's half-maximum window by the Igor rule.
    d0_nm : float or None
        Reference d-spacing of the reflection in nm, for strain.

    Returns
    -------
    QPeakFits
        Arrays with the leading shape ``intensity.shape[:-1]``.

    Raises
    ------
    InputError
        Invalid Q values, intensity shape, line shape, window or d0. A profile
        that cannot be fitted is reported in ``status``, not raised.

    Notes
    -----
    The fit is unweighted least squares, as in Igor. The model is
    ``background + amplitude * f(q - center)`` with ``f(0) = 1``.
    """
    q = np.asarray(q_nm_inv)
    if q.ndim != 1 or len(q) < 2 or q.dtype.kind not in "iuf":
        raise InputError("q_nm_inv must be a one-dimensional real array with at least two values")
    q = q.astype(np.float64)
    if not np.isfinite(q).all() or (np.diff(q) <= 0).any():
        raise InputError("q_nm_inv must be finite and strictly increasing")
    y = np.asarray(intensity)
    if y.ndim < 1 or y.shape[-1] != len(q) or y.dtype.kind not in "iuf":
        raise InputError(f"intensity must be a real array with last dimension {len(q)}, got {y.shape}")
    y = y.astype(np.float64)
    if shape not in SHAPES:
        raise InputError(f"shape must be one of {SHAPES}")
    if window is not None:
        try:
            if len(window) != 2 or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in window):
                raise TypeError
            window = (float(window[0]), float(window[1]))
        except TypeError as error:
            raise InputError("window must be (q_lo, q_hi) in 1/nm") from error
        if not np.isfinite(window).all() or window[0] >= window[1]:
            raise InputError("window must be finite with q_lo < q_hi")
    q0 = np.nan if d0_nm is None else 2*np.pi/_number(d0_nm, "d0_nm", positive=True)

    leading = y.shape[:-1]
    n_parameters = _PARAMETERS[shape]
    arrays = {name: np.full(leading, np.nan) for name in _FLOAT_FIELDS}
    arrays["status"] = np.full(leading, "failed", dtype="<U14")
    arrays["errors_valid"] = np.zeros(leading, dtype=bool)
    arrays["window_nm_inv"] = np.full(leading+(2,), np.nan)
    arrays["n_points"] = np.zeros(leading, dtype=np.int64)
    for index in np.ndindex(*leading):
        status, result = _one(q, y[index], shape, window, n_parameters)
        arrays["status"][index] = status
        if result is None:
            continue
        physical, covariance, fitted_window, n_points, rms = result
        derived = _derived(shape, physical)
        errors = _propagate(shape, physical, covariance) if covariance is not None else np.full(len(derived), np.nan)
        for name, value in zip(("center_nm_inv", "fwhm_nm_inv", "gaussian_fwhm_nm_inv", "lorentzian_fwhm_nm_inv",
                                "amplitude", "background", "area"), derived):
            arrays[name][index] = value
        for name, value in zip(("center_error_nm_inv", "fwhm_error_nm_inv", None, None,
                                "amplitude_error", "background_error", "area_error"), errors):
            if name is not None:
                arrays[name][index] = value
        arrays["errors_valid"][index] = covariance is not None
        arrays["window_nm_inv"][index] = fitted_window
        arrays["n_points"][index] = n_points
        arrays["rms_residual"][index] = rms
        center = derived[0]
        arrays["delta_q_nm_inv"][index] = center-q0
        arrays["strain"][index] = q0/center-1
        arrays["strain_error"][index] = q0*arrays["center_error_nm_inv"][index]/center**2
    settings = {"shape": shape, "window": "half_maximum" if window is None else list(window),
                "d0_nm": None if d0_nm is None else float(d0_nm), "weights": "none",
                "fwhm": "Olivero-Longbothum for voigt; exact for lorentzian and gaussian",
                "algorithm": "EnergyScansN-fitOneQhist-v1"}
    return QPeakFits(arrays, q0, settings)
