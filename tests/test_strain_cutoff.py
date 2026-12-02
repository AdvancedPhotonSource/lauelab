# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""One-pass angular-residual cutoff and its guardrail."""

from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lauelab.indexing import InputError
from lauelab.strain import StrainRefiner, refine_deviatoric, save_strain_results
from strain_cases import case

HKL12 = np.array(
    [
        [1, 1, 1],
        [1, 2, 3],
        [2, 1, -3],
        [2, 3, 1],
        [4, 1, 2],
        [1, -2, 1],
        [-2, 3, 1],
        [2, 1, 1],
        [-1, 1, 1],
        [1, 3, -2],
        [3, 1, 1],
        [1, 1, 3],
    ]
)


def outlier_case():
    """Exact directions of a known deformation, with reflection 0 moved off them."""
    ref, b, initial, _, expected = case()
    q = HKL12 @ b
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[0] = Rotation.from_rotvec([0, 0.01, 0]).apply(q[0])
    return ref, initial, q, expected


def moved_angle_deg():
    _, b, _, _, _ = case()
    exact = HKL12[0] @ b
    exact /= np.linalg.norm(exact)
    moved = outlier_case()[2][0]
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(exact, moved)), exact @ moved))


def fit(**options):
    ref, initial, q, _ = outlier_case()
    return refine_deviatoric(q, HKL12, reference=ref, initial_reciprocal=initial, **options)


def test_without_a_cutoff_every_reflection_is_kept_and_no_evidence_is_recorded():
    result = fit()
    assert result.kept.all() and not result.kept.flags.writeable
    assert result.initial_angular_residual_deg is None
    assert not result.trim_skipped
    assert result.n_reflections_input == result.n_reflections_kept == 12
    assert result.rms_kept_error_deg == result.rms_error_deg
    assert result.provenance["max_residual_deg"] is None
    assert "cutoff_outcome" not in result.provenance


def test_cutoff_that_removes_nothing_reports_the_fit_to_all_reflections():
    plain = fit()
    result = fit(max_residual_deg=1.0)
    assert result.success and result.kept.all() and not result.trim_skipped
    np.testing.assert_array_equal(result.tensor, plain.tensor)
    np.testing.assert_array_equal(result.initial_angular_residual_deg, plain.angular_residual_deg)
    assert result.provenance["cutoff_outcome"] == "none_rejected"


def test_one_pass_trim_refits_once_and_predicts_every_input_row():
    _, initial, q, expected = outlier_case()
    plain = fit()
    result = fit(max_residual_deg=0.1)
    candidates = plain.angular_residual_deg <= 0.1
    assert result.success, result.message
    assert not candidates[0] and 0 < candidates.sum() < 12
    np.testing.assert_array_equal(result.kept, candidates)
    np.testing.assert_array_equal(result.initial_angular_residual_deg, plain.angular_residual_deg)
    assert not result.trim_skipped
    assert result.n_reflections_kept == candidates.sum()
    # The removed outlier no longer biases the fit, which recovers the exact tensor.
    np.testing.assert_allclose(result.tensor_in("crystal"), expected, atol=1e-12)
    assert result.rms_kept_error_deg < 1e-9 < plain.rms_error_deg
    assert result.rms_error_deg == pytest.approx(np.sqrt(np.mean(result.angular_residual_deg**2)))
    assert result.angular_residual_deg[0] == pytest.approx(moved_angle_deg(), abs=1e-10)
    assert np.isfinite(result.predicted_qhat).all() and result.predicted_qhat.shape == (12, 3)
    first = result.provenance["initial_fit"]
    assert result.provenance["cutoff_outcome"] == "refit"
    assert first["status"] == "converged" and first["nfev"] > 0
    assert first["rms_error_deg"] == pytest.approx(plain.rms_error_deg, rel=1e-12)
    table = result.reflections
    np.testing.assert_array_equal(table["kept"], candidates)
    np.testing.assert_array_equal(
        table["initial_angular_residual_deg"], plain.angular_residual_deg
    )


@pytest.mark.parametrize(
    "options",
    [
        {"max_residual_deg": 0.1, "min_reflections": 10},
        {"max_residual_deg": 0.03},  # Three candidates: 2*3 <= 8 parameters.
    ],
)
def test_guardrail_keeps_the_fit_to_all_reflections(options):
    plain = fit()
    result = fit(**options)
    candidates = plain.angular_residual_deg <= options["max_residual_deg"]
    assert not candidates.all()
    assert result.trim_skipped and result.kept.all() and result.success
    np.testing.assert_array_equal(result.tensor, plain.tensor)
    np.testing.assert_array_equal(result.initial_angular_residual_deg, plain.angular_residual_deg)
    assert result.provenance["cutoff_outcome"] == "guardrail"


def test_failed_second_fit_keeps_its_status_and_the_cutoff_evidence():
    trimmed = fit(max_residual_deg=0.1)
    first = trimmed.provenance["initial_fit"]["condition_number"]
    assert trimmed.condition_number > first
    limit = (first + trimmed.condition_number) / 2
    result = fit(max_residual_deg=0.1, condition_limit=limit)
    assert result.status == "ill_conditioned"
    assert np.isnan(result.tensor).all()
    np.testing.assert_array_equal(result.kept, trimmed.kept)
    np.testing.assert_array_equal(
        result.initial_angular_residual_deg, trimmed.initial_angular_residual_deg
    )
    assert np.isfinite(result.predicted_qhat).all() and np.isfinite(result.reciprocal).all()
    assert result.provenance["initial_fit"]["status"] == "converged"


def test_failed_first_fit_is_not_trimmed():
    stopped = fit(max_residual_deg=0.1, max_nfev=1)
    assert stopped.status == "nonconverged"
    assert stopped.kept.all() and not stopped.trim_skipped
    np.testing.assert_array_equal(stopped.initial_angular_residual_deg, stopped.angular_residual_deg)
    assert stopped.provenance["cutoff_outcome"] == "initial_fit_failed"
    ref, initial, q, _ = outlier_case()
    sparse = refine_deviatoric(
        q[:4], HKL12[:4], reference=ref, initial_reciprocal=initial, max_residual_deg=0.1
    )
    assert sparse.status == "insufficient_support"
    assert sparse.initial_angular_residual_deg.shape == (4,)
    assert np.isnan(sparse.initial_angular_residual_deg).all()


@pytest.mark.parametrize(
    "options",
    [
        {"max_residual_deg": -0.1},
        {"max_residual_deg": np.nan},
        {"max_residual_deg": True},
        {"min_reflections": 0},
        {"min_reflections": 2.0},
        {"min_reflections": True},
    ],
)
def test_invalid_cutoff_settings_are_errors(options):
    with pytest.raises(InputError):
        fit(**options)
    ref, _, _, _ = outlier_case()
    with pytest.raises(InputError):
        StrainRefiner(ref, **options)


def test_refiner_carries_the_cutoff_and_replace_validates_it():
    ref, initial, q, _ = outlier_case()
    refiner = StrainRefiner(ref, max_residual_deg=0.1, min_reflections=5)
    from lauelab.strain import StrainReflections

    result = refiner.refine(StrainReflections(q, HKL12, initial))
    assert result.provenance["max_residual_deg"] == 0.1
    assert result.provenance["min_reflections"] == 5
    assert not result.kept[0]
    assert refiner.replace(max_residual_deg=None).max_residual_deg is None
    assert refiner.max_residual_deg == 0.1
    with pytest.raises(InputError):
        refiner.replace(min_reflections=-1)


def test_results_reject_inconsistent_cutoff_evidence():
    result = fit(max_residual_deg=0.1)
    with pytest.raises(InputError, match="initial residuals"):
        replace(result, initial_angular_residual_deg=None)
    with pytest.raises(InputError, match="skipped cutoff"):
        replace(result, trim_skipped=True)
    with pytest.raises(InputError, match="kept"):
        replace(result, kept=result.kept.astype(int))
    with pytest.raises(InputError, match="redundant"):
        kept = np.zeros(12, dtype=bool)
        kept[[2, 8, 9, 10]] = True
        replace(result, kept=kept)


def test_version_one_files_cannot_store_cutoff_results(tmp_path):
    for result in (fit(max_residual_deg=1.0), fit(max_residual_deg=0.1)):
        with pytest.raises(InputError, match="version 2 stores them only"):
            save_strain_results(result, tmp_path / "strain.h5")
    assert not list(tmp_path.iterdir())
    save_strain_results(fit(), tmp_path / "strain.h5")


def with_provenance(result, **changes):
    return replace(result, provenance_json=json.dumps({**result.provenance, **changes}))


def test_kept_must_be_the_reflections_within_the_cutoff():
    trimmed = fit(max_residual_deg=0.1)
    with pytest.raises(InputError, match="cutoff_outcome 'refit'"):
        replace(trimmed, kept=np.roll(trimmed.kept, 1))
    with pytest.raises(InputError, match="refit"):
        with_provenance(trimmed, max_residual_deg=0.2)
    with pytest.raises(InputError, match="refit"):
        with_provenance(trimmed, min_reflections=12)
    with pytest.raises(InputError, match="max_residual_deg"):
        with_provenance(trimmed, max_residual_deg=None)
    with pytest.raises(InputError, match="cutoff_outcome"):
        with_provenance(trimmed, cutoff_outcome="none")
    # A failed second fit keeps the same mask rule.
    first = trimmed.provenance["initial_fit"]["condition_number"]
    failed = fit(
        max_residual_deg=0.1, condition_limit=(first + trimmed.condition_number) / 2
    )
    assert failed.status == "ill_conditioned"
    with pytest.raises(InputError, match="refit"):
        replace(failed, kept=np.roll(failed.kept, 1))
    with pytest.raises(InputError, match="refit"):
        replace(failed, kept=np.ones(12, dtype=bool), trim_skipped=True)
    plain = fit()
    with pytest.raises(InputError, match="initial residuals"):
        with_provenance(plain, max_residual_deg=0.1)


def test_guardrail_requires_a_cutoff_that_would_keep_too_few():
    guarded = fit(max_residual_deg=0.1, min_reflections=10)
    assert guarded.trim_skipped
    with pytest.raises(InputError, match="guardrail"):
        replace(guarded, trim_skipped=False)
    with pytest.raises(InputError, match="guardrail"):
        # Enough candidates remain without the minimum.
        with_provenance(guarded, min_reflections=None)
    with pytest.raises(InputError, match="guardrail"):
        # A cutoff that rejects nothing has no guardrail.
        with_provenance(guarded, max_residual_deg=1.0)
    initial = guarded.initial_angular_residual_deg.copy()
    initial[0] = 0.01
    with pytest.raises(InputError, match="guardrail"):
        replace(guarded, initial_angular_residual_deg=initial)


def test_none_rejected_requires_every_residual_within_the_cutoff():
    complete = fit(max_residual_deg=1.0)
    assert complete.provenance["cutoff_outcome"] == "none_rejected"
    initial = complete.initial_angular_residual_deg.copy()
    initial[3] = 1.5
    with pytest.raises(InputError, match="none_rejected"):
        replace(complete, initial_angular_residual_deg=initial)
    with pytest.raises(InputError, match="none_rejected"):
        with_provenance(complete, max_residual_deg=0.1)
    with pytest.raises(InputError, match="none_rejected"):
        replace(complete, trim_skipped=True)
    stopped = fit(max_residual_deg=1.0, max_nfev=1)
    assert stopped.provenance["cutoff_outcome"] == "initial_fit_failed"
    with pytest.raises(InputError, match="none_rejected"):
        with_provenance(stopped, cutoff_outcome="none_rejected")
    with pytest.raises(InputError, match="initial_fit_failed"):
        with_provenance(complete, cutoff_outcome="initial_fit_failed")
