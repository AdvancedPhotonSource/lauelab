# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Q-peak fits: analytic recovery, the Igor half-maximum window, errors and strain."""

import math

import numpy as np
import pytest
from scipy.special import voigt_profile

from lauelab.energy import QPeakFits, fit_q_peaks
from lauelab.energy._fit import _half_maximum_window
from lauelab.indexing import InputError

Q = np.linspace(20., 22., 201)
CENTER, HEIGHT, BACKGROUND = 21.03, 50., 3.
GAMMA, SIGMA = 0.05, 0.04  # Lorentzian HWHM and Gaussian standard deviation, 1/nm


def lorentzian(q=Q, center=CENTER):
    return BACKGROUND + HEIGHT*GAMMA**2/((q-center)**2+GAMMA**2)


def gaussian(q=Q, center=CENTER):
    return BACKGROUND + HEIGHT*np.exp(-0.5*((q-center)/SIGMA)**2)


def voigt(q=Q, center=CENTER):
    return BACKGROUND + HEIGHT*voigt_profile(q-center, SIGMA, GAMMA)/voigt_profile(0, SIGMA, GAMMA)


def numerical_fwhm(profile):
    fine = np.linspace(CENTER-1, CENTER+1, 2_000_001)
    above = fine[profile(fine)-BACKGROUND >= HEIGHT/2]
    return above[-1]-above[0]


@pytest.mark.parametrize("shape, profile, area", [
    ("lorentzian", lorentzian, math.pi*HEIGHT*GAMMA),
    ("gaussian", gaussian, HEIGHT*SIGMA*math.sqrt(2*math.pi)),
    ("voigt", voigt, HEIGHT/voigt_profile(0, SIGMA, GAMMA)),
])
def test_exact_profiles_recover_height_area_width_and_center(shape, profile, area):
    fits = fit_q_peaks(Q, profile(), shape=shape)
    assert fits.status == "fitted" and fits.success and fits.errors_valid
    assert fits.center_nm_inv == pytest.approx(CENTER, abs=1e-9)
    assert fits.amplitude == pytest.approx(HEIGHT, rel=1e-8)
    assert fits.background == pytest.approx(BACKGROUND, abs=1e-7)
    # The area is the full integral above background, by independent quadrature.
    fine = np.linspace(CENTER-400, CENTER+400, 8_000_001)
    assert fits.area == pytest.approx(area, rel=1e-8)
    assert np.trapezoid(profile(fine)-BACKGROUND, fine) == pytest.approx(area, rel=2e-3 if shape != "gaussian" else 1e-9)
    # FWHM: exact for the pure shapes, Olivero-Longbothum (0.02 %) for the Voigt.
    # The sampled numerical width is within 2e-6 1/nm of the true width.
    assert fits.fwhm_nm_inv == pytest.approx(numerical_fwhm(profile), rel=2.5e-4 if shape == "voigt" else 5e-5)
    assert fits.n_points >= 5 and fits.rms_residual < 1e-6
    assert fits.window_nm_inv.shape == (2,)
    assert fits.window_nm_inv[0] < CENTER < fits.window_nm_inv[1]
    expected = {"lorentzian": (0, 2*GAMMA), "gaussian": (2*math.sqrt(2*math.log(2))*SIGMA, 0),
                "voigt": (2*math.sqrt(2*math.log(2))*SIGMA, 2*GAMMA)}[shape]
    np.testing.assert_allclose([fits.gaussian_fwhm_nm_inv, fits.lorentzian_fwhm_nm_inv], expected, rtol=1e-7, atol=1e-12)


def test_reported_center_error_matches_the_scatter_of_repeated_fits():
    rng = np.random.default_rng(20261206)
    profiles = lorentzian() + rng.normal(0, 1.0, (300, len(Q)))
    fits = fit_q_peaks(Q, profiles, window=(20.8, 21.3))
    assert fits.success.all() and fits.errors_valid.all()
    scatter = np.std(fits.center_nm_inv)
    assert np.mean(fits.center_error_nm_inv) == pytest.approx(scatter, rel=0.15)
    assert np.std(fits.fwhm_nm_inv) == pytest.approx(np.mean(fits.fwhm_error_nm_inv), rel=0.15)


def test_strain_is_exact_d_over_d0_minus_one_with_propagated_error():
    d0 = 2*math.pi/21.0
    fits = fit_q_peaks(Q, lorentzian() + np.random.default_rng(3).normal(0, 0.3, len(Q)), d0_nm=d0)
    assert fits.q0_nm_inv == pytest.approx(21.0)
    # A center above Q0 is a smaller spacing: compressive (negative) strain.
    assert fits.strain == pytest.approx(21.0/fits.center_nm_inv-1, rel=1e-14) and fits.strain < 0
    assert fits.delta_q_nm_inv == pytest.approx(fits.center_nm_inv-21.0)
    assert fits.strain_error == pytest.approx(21.0*fits.center_error_nm_inv/fits.center_nm_inv**2)
    plain = fit_q_peaks(Q, lorentzian())
    assert math.isnan(plain.q0_nm_inv) and np.isnan(plain.strain) and np.isnan(plain.strain_error)
    for d0 in (0, -1, np.nan, np.inf, "1", True):
        with pytest.raises(InputError, match="d0_nm"):
            fit_q_peaks(Q, lorentzian(), d0_nm=d0)


def test_results_keep_the_leading_shape_and_report_unfittable_profiles():
    flat = np.full(len(Q), 2.)
    sparse = np.full(len(Q), np.nan)
    sparse[[3, 50, 90, 120, 150]] = 1.
    profiles = np.stack([[lorentzian(), flat, sparse], [gaussian(), voigt(), lorentzian(center=21.5)]])
    fits = fit_q_peaks(Q, profiles)
    assert isinstance(fits, QPeakFits)
    assert fits.status.shape == fits.center_nm_inv.shape == (2, 3) and fits.window_nm_inv.shape == (2, 3, 2)
    assert fits.status.tolist() == [["fitted", "no_peak", "too_few_points"], ["fitted", "fitted", "fitted"]]
    assert np.isnan(fits.center_nm_inv[0, 1:]).all() and not fits.errors_valid[0, 1:].any()
    assert fits.n_points[0, 1:].tolist() == [0, 0]
    with pytest.raises(ValueError):
        fits.center_nm_inv[0, 0] = 1
    with pytest.raises(InputError, match="exactly"):
        QPeakFits({"status": fits.status}, np.nan, fits.settings)
    single = fit_q_peaks(Q, lorentzian())
    assert single.center_nm_inv.shape == () and single.status.shape == ()
    assert single.settings == {"shape": "lorentzian", "window": "half_maximum", "d0_nm": None, "weights": "none",
                               "fwhm": "Olivero-Longbothum for voigt; exact for lorentzian and gaussian",
                               "algorithm": "EnergyScansN-fitOneQhist-v1"}


def test_zero_residual_degrees_of_freedom_keep_the_center_but_not_errors():
    q = Q[101:106]  # five points around the center, five Voigt parameters
    fits = fit_q_peaks(q, voigt(q), shape="voigt", window=(q[0], q[-1]))
    assert fits.status == "too_few_points"  # fewer than six finite points in the profile
    padded = np.full(len(Q), np.nan)
    padded[101:106] = voigt(q)
    padded[[0, 200]] = BACKGROUND
    fits = fit_q_peaks(Q, padded, shape="voigt", window=(q[0], q[-1]))
    assert fits.status == "fitted" and fits.n_points == 5
    assert not fits.errors_valid and np.isnan(fits.center_error_nm_inv) and np.isnan(fits.strain_error)
    assert np.isfinite(fits.center_nm_inv)


def test_a_non_positive_amplitude_is_no_peak_but_fitted_is_not_a_significance_test():
    noise = 10 + np.random.default_rng(1).normal(0, 1.0, (50, len(Q)))
    fits = fit_q_peaks(Q, noise, window=(20.5, 21.5))
    # With an explicit window, "no_peak" comes only from a fitted amplitude <= 0.
    assert set(fits.status.tolist()) <= {"fitted", "no_peak", "failed"}
    assert (fits.status == "no_peak").any() and (fits.amplitude[fits.success] > 0).all()
    # Noise can still be fitted with a positive amplitude, of the size of its error.
    valid = fits.success & fits.errors_valid
    assert np.median(fits.amplitude[valid]/fits.amplitude_error[valid]) < 5


def test_a_center_outside_the_fitted_points_is_a_failed_fit():
    ramp = np.linspace(0, 10, len(Q))
    fits = fit_q_peaks(Q, ramp, window=(20.5, 21.0))
    assert fits.status == "failed" and np.isnan(fits.center_nm_inv)


class TestHalfMaximumWindow:
    """Igor getPercentOfPeak(Qhist, 0.5, lo, hi, 5) on original indices."""

    def test_walk_includes_the_first_point_below_half_on_each_side(self):
        y = np.array([0, 1, 2, 6, 10, 9, 7, 4, 1, 0, 0, 0.])
        assert _half_maximum_window(y) == (2, 7)

    def test_half_uses_max_of_min_and_zero(self):
        y = np.array([-20, -20, 4, 6, 10, 6, 4, 3, -20, -20.])
        # half = 5 gives (2, 6), widened to (1, 7); half = (10-20)/2 would give (1, 8).
        assert _half_maximum_window(y) == (1, 7)

    def test_maximum_must_not_be_within_two_points_of_either_end(self):
        y = np.zeros(12)
        # Widening to five steps is clamped at the profile ends.
        for index, expected in ((1, None), (2, (0, 5)), (9, (6, 11)), (10, None)):
            peak = y.copy()
            peak[index] = 10
            window = _half_maximum_window(peak)
            assert window == expected
            if window is not None:
                assert window[1]-window[0] == 5

    def test_a_side_that_never_crosses_ends_at_the_profile_end(self):
        y = np.array([0, 0, 1, 2, 10, 9, 9, 8, 7, 6.])
        assert _half_maximum_window(y) == (3, 9)

    def test_nan_is_passed_over_and_not_fitted(self):
        y = np.array([0, 0, 1, np.nan, 10, 9, np.nan, 7, 1, 0, 0.])
        assert _half_maximum_window(y) == (2, 8)

    def test_a_flat_profile_has_no_peak(self):
        assert _half_maximum_window(np.full(10, 3.)) is None


@pytest.mark.parametrize("q, intensity, options, message", [
    (Q[::-1], lorentzian(), {}, "strictly increasing"),
    (Q, lorentzian()[:-1], {}, "last dimension"),
    (Q, lorentzian(), {"shape": "pseudo-voigt"}, "shape"),
    (Q, lorentzian(), {"window": (21.0, 20.0)}, "q_lo < q_hi"),
    (Q, lorentzian(), {"window": (21.0,)}, "window"),
    (Q, lorentzian().astype(complex), {}, "real array"),
])
def test_invalid_arguments_raise(q, intensity, options, message):
    with pytest.raises(InputError, match=message):
        fit_q_peaks(q, intensity, **options)
