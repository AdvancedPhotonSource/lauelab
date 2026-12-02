# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Owned strain results and aligned notebook tables."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from lauelab.indexing.errors import InputError
from ._inputs import StrainReflections, _provenance, _readonly
from ._layout import STATUSES
from ._tensor import (
    principal_strains,
    _cell_parameters,
    _coordinates,
    _mask,
    _orientation,
    _strain,
    _matrix,
)


@dataclass(frozen=True)
class StrainResult:
    """Independent evidence for one pattern's deviatoric-strain refinement.

    ``tensor`` is (3,3), dimensionless tensor shear in ``coordinates``.
    ``reciprocal`` and ``reference_reciprocal`` are rows in 1/nm including
    2π. ``rotation`` is the fitted canonical-cell orientation. Failed fits
    have a NaN tensor; a finite candidate lattice may remain for diagnosis.
    ``measurements`` preserves selected inputs and source identities.
    Predictions/residuals follow that same row order. Arrays are owned and
    read-only; provenance access returns a copy. Convergence/support are
    numerical diagnostics, not calibrated experimental confidence.

    Attributes
    ----------
    status, message : str
        Numerical outcome and diagnostic explanation. ``success`` is true
        only for ``"converged"``.
    coordinates, fit_mask : str
        Tensor frame and six effective cell-parameter flags.
    tensor, rotation : numpy.ndarray
        Dimensionless strain and proper fitted canonical-cell rotation,
        each shape ``(3, 3)``.
    reciprocal, reference_reciprocal : numpy.ndarray
        Refined and reference reciprocal rows, shape ``(3, 3)``, 1/nm with 2π.
    cell_parameters, working_cell_parameters : numpy.ndarray
        Final volume-normalized and pre-normalization fitted cell values,
        respectively: a,b,c in nm, alpha,beta,gamma in degrees, shape ``(6,)``.
    measurements : StrainReflections
        Original prepared inputs, identities and calibration snapshot.
    predicted_qhat, predicted_xy, angular_residual_deg : numpy.ndarray
        Aligned unit directions ``(n, 3)``, zero-based frame pixels ``(n, 2)``
        and nonnegative angular errors in degrees ``(n,)``. Unavailable
        predictions are NaN.
    n_parameters, rank, nfev : int
        Free parameter count, joint Jacobian rank and optimizer evaluations.
    condition_number : float
        Joint Jacobian condition number; infinity when unavailable.
    provenance_json : str
        JSON snapshot of effective model, optimizer settings and conventions.
    kept : numpy.ndarray
        Boolean ``(n,)`` mask of the reflections in the reported fit. All
        true unless an angular-residual cutoff removed reflections.
    trim_skipped : bool
        True when a cutoff would have left too few reflections, so the
        reported fit uses all of them.
    initial_angular_residual_deg : numpy.ndarray or None
        Angular errors of the fit to all reflections, ``(n,)`` in degrees,
        which the cutoff compares. NaN where unavailable; None when no
        cutoff was configured. With them, ``kept`` and ``trim_skipped``
        must be those that ``max_residual_deg``, ``min_reflections`` and
        ``cutoff_outcome`` of the provenance give.
    """

    status: str
    message: str
    coordinates: str
    fit_mask: str
    tensor: np.ndarray
    reciprocal: np.ndarray
    reference_reciprocal: np.ndarray
    rotation: np.ndarray
    cell_parameters: np.ndarray
    working_cell_parameters: np.ndarray
    measurements: StrainReflections
    predicted_qhat: np.ndarray
    predicted_xy: np.ndarray
    angular_residual_deg: np.ndarray
    n_parameters: int
    rank: int
    condition_number: float
    nfev: int
    provenance_json: str = field(default="{}", repr=False)
    kept: np.ndarray | None = field(default=None, repr=False)
    trim_skipped: bool = False
    initial_angular_residual_deg: np.ndarray | None = field(default=None, repr=False)

    def __setstate__(self, state):
        # Pickling (for example from a worker process) drops the read-only flag.
        for value in state.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        self.__dict__.update(state)

    def __post_init__(self):
        if self.status not in STATUSES:
            raise InputError(f"unknown strain status {self.status!r}")
        _coordinates(self.coordinates)
        mask, _ = _mask(self.fit_mask)
        if not isinstance(self.measurements, StrainReflections):
            raise TypeError("measurements must be StrainReflections")
        n = len(self.measurements.hkl)
        shapes = {
            "tensor": (3, 3),
            "reciprocal": (3, 3),
            "reference_reciprocal": (3, 3),
            "rotation": (3, 3),
            "cell_parameters": (6,),
            "working_cell_parameters": (6,),
            "predicted_qhat": (n, 3),
            "predicted_xy": (n, 2),
            "angular_residual_deg": (n,),
        }
        for name, shape in shapes.items():
            value = np.asarray(getattr(self, name))
            if (
                value.dtype.kind not in "iuf"
                or value.shape != shape
                or np.isinf(value).any()
            ):
                raise InputError(
                    f"{name} must be a real array with shape {shape}, without infinities"
                )
            object.__setattr__(self, name, _readonly(value))
        _matrix(self.reference_reciprocal, "reference_reciprocal")
        kept = np.ones(n, dtype=bool) if self.kept is None else np.asarray(self.kept)
        if kept.dtype != np.bool_ or kept.shape != (n,):
            raise InputError(f"kept must be a boolean array with shape ({n},)")
        object.__setattr__(self, "kept", _readonly(kept, bool))
        if not isinstance(self.trim_skipped, (bool, np.bool_)):
            raise InputError("trim_skipped must be boolean")
        object.__setattr__(self, "trim_skipped", bool(self.trim_skipped))
        initial = self.initial_angular_residual_deg
        if initial is not None:
            initial = np.asarray(initial)
            if (
                initial.dtype.kind not in "iuf"
                or initial.shape != (n,)
                or np.isinf(initial).any()
                or np.any(initial < 0)
            ):
                raise InputError(
                    f"initial_angular_residual_deg must be nonnegative with shape ({n},), without infinities"
                )
            object.__setattr__(self, "initial_angular_residual_deg", _readonly(initial))
        elif self.trim_skipped or not kept.all():
            raise InputError("a residual cutoff result requires initial residuals")
        if self.trim_skipped and not kept.all():
            raise InputError("a skipped cutoff retains every reflection")
        if not kept.all() and not np.isfinite(initial[kept]).all():
            raise InputError("kept reflections require finite initial residuals")
        for name in ("n_parameters", "rank", "nfev"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < 0
            ):
                raise InputError(f"{name} must be a nonnegative integer")
        if self.n_parameters != 3 + int(mask.sum()) or self.rank > self.n_parameters:
            raise InputError("parameter/rank diagnostics disagree with the fit mask")
        if np.isnan(self.condition_number) or self.condition_number < 1:
            raise InputError("condition_number must be >=1 or infinity")
        provenance = _provenance(self.provenance_json)
        if self.success:
            _matrix(self.reciprocal)
            if (
                self.measurements.initial_reciprocal is None
                or 2 * self.n_reflections_kept <= self.n_parameters
            ):
                raise InputError(
                    "a converged result requires a starting lattice and redundant measurements"
                )
            for name in (
                "tensor",
                "rotation",
                "cell_parameters",
                "working_cell_parameters",
                "predicted_qhat",
            ):
                if not np.isfinite(getattr(self, name)).all():
                    raise InputError(f"converged result {name} must be finite")
            if not np.allclose(
                self.rotation, _orientation(self.reciprocal), rtol=0, atol=1e-10
            ) or not np.allclose(
                self.rotation @ self.rotation.T, np.eye(3), rtol=0, atol=1e-10
            ):
                raise InputError(
                    "recorded rotation disagrees with the fitted canonical-cell orientation"
                )
            if (
                abs(
                    np.linalg.slogdet(self.reciprocal)[1]
                    - np.linalg.slogdet(self.reference_reciprocal)[1]
                )
                > 1e-10
            ):
                raise InputError("refined cell does not preserve reference volume")
            if not np.allclose(
                self.cell_parameters,
                _cell_parameters(self.reciprocal),
                rtol=1e-11,
                atol=1e-11,
            ):
                raise InputError(
                    "recorded cell parameters disagree with the refined reciprocal lattice"
                )
            predicted = self.measurements.hkl @ self.reciprocal
            predicted /= np.linalg.norm(predicted, axis=1)[:, None]
            if not np.allclose(self.predicted_qhat, predicted, rtol=0, atol=1e-11):
                raise InputError(
                    "predicted directions disagree with fitted lattice and HKLs"
                )
            angles = np.degrees(
                np.arctan2(
                    np.linalg.norm(np.cross(predicted, self.measurements.qhat), axis=1),
                    np.sum(predicted * self.measurements.qhat, axis=1),
                )
            )
            if not np.allclose(self.angular_residual_deg, angles, rtol=0, atol=1e-10):
                raise InputError(
                    "angular residuals disagree with measured/predicted directions"
                )
            expected = _strain(
                self.reciprocal, self.reference_reciprocal, self.coordinates
            )
            if not np.allclose(self.tensor, expected, rtol=0, atol=1e-11):
                raise InputError(
                    "tensor disagrees with the recorded lattice/reference/frame"
                )
            if (
                self.rank != self.n_parameters
                or not np.isfinite(self.angular_residual_deg).all()
            ):
                raise InputError(
                    "a converged result requires full rank and finite residuals"
                )
        elif not np.isnan(self.tensor).all():
            raise InputError(
                "unsuccessful results must mark the tensor unavailable with NaNs"
            )
        self._check_cutoff(provenance)

    def _check_cutoff(self, provenance):
        """Check kept and trim_skipped against the recorded cutoff and its outcome."""
        limit = provenance.get("max_residual_deg")
        initial = self.initial_angular_residual_deg
        if initial is None:
            if limit is not None:
                raise InputError("a residual cutoff result requires initial residuals")
            return
        minimum = provenance.get("min_reflections")
        if (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not np.isfinite(limit)
            or limit < 0
            or (
                minimum is not None
                and (isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 1)
            )
        ):
            raise InputError(
                "initial residuals require the recorded max_residual_deg and min_reflections"
            )
        outcome = provenance.get("cutoff_outcome")
        kept, n = self.kept, len(self.kept)
        n_kept = int(kept.sum())
        with np.errstate(invalid="ignore"):
            candidates = initial <= limit
        n_candidates = int(candidates.sum())
        too_few = n_candidates < (minimum or 0) or 2 * n_candidates <= self.n_parameters
        # Without a second fit the reported fit is the one that was compared.
        same_fit = np.array_equal(initial, self.angular_residual_deg, equal_nan=True)
        if outcome == "refit":
            valid = (
                np.array_equal(kept, candidates)
                and n_kept < n
                and not too_few
                and not self.trim_skipped
            )
        elif outcome == "guardrail":
            valid = (
                n_candidates < n
                and too_few
                and kept.all()
                and self.trim_skipped
                and self.success
                and same_fit
            )
        elif outcome == "none_rejected":
            valid = (
                n_candidates == n
                and kept.all()
                and not self.trim_skipped
                and self.success
                and same_fit
            )
        elif outcome == "initial_fit_failed":
            valid = (
                not self.success and kept.all() and not self.trim_skipped and same_fit
            )
        else:
            raise InputError(f"unknown cutoff_outcome {outcome!r}")
        if not valid:
            raise InputError(
                f"kept, trim_skipped and residuals disagree with cutoff_outcome {outcome!r}"
            )

    @property
    def success(self):
        return self.status == "converged"

    @property
    def provenance(self):
        return _provenance(self.provenance_json)

    @property
    def frame_id(self):
        return self.measurements.frame_id

    @property
    def pattern_index(self):
        return self.measurements.pattern_index

    @property
    def rms_error_deg(self):
        """RMS angular error over all input reflections, in degrees."""
        return _rms(self.angular_residual_deg)

    @property
    def rms_kept_error_deg(self):
        """RMS angular error over the kept reflections, in degrees."""
        return _rms(self.angular_residual_deg[self.kept])

    @property
    def n_reflections_input(self):
        """Number of prepared input reflections."""
        return len(self.kept)

    @property
    def n_reflections_kept(self):
        """Number of reflections in the reported fit."""
        return int(self.kept.sum())

    @property
    def principal_strains(self):
        """Signed principal strains ``[min, mid, max]``, shape ``(3,)``.

        Eigenvalues of the deviatoric tensor; the same in every frame. NaN
        for an unsuccessful fit.
        """
        values = principal_strains(self.tensor)
        values.setflags(write=False)
        return values

    @property
    def max_shear_strain(self):
        """Half the difference of the largest and smallest principal strains.

        Tensor shear, without engineering-shear doubling; NaN for an
        unsuccessful fit.
        """
        values = self.principal_strains
        return float(0.5 * (values[2] - values[0]))

    def tensor_in(self, coordinates="beamline"):
        """Return tensor components in a named Igor frame without refitting."""
        _coordinates(coordinates)
        if not self.success:
            return np.full((3, 3), np.nan)
        return _strain(self.reciprocal, self.reference_reciprocal, coordinates)

    @property
    def von_mises_strain(self):
        """Return Igor's scalar ``sqrt(3/2 * sum(epsilon_dev**2))``."""
        return float(np.sqrt(1.5 * np.sum(self.tensor**2)))

    @property
    def sum_abs_epsilon_crystal(self):
        """Crystal-frame component sum; this quantity is not rotation invariant."""
        return float(np.sum(np.abs(self.tensor_in("crystal"))))

    @property
    def predicted_energy_kev(self):
        """Calculated reflection energies using Igor's hc=1.239841857 keV nm.

        These are predictions, not measured energies. Invalid incident-beam
        scattering directions and unavailable fitted lattices return NaN.
        """
        q = self.measurements.hkl @ self.reciprocal
        sine = -self.predicted_qhat[:, 2]
        energy = np.full(len(q), np.nan)
        np.divide(
            1.239841857 * np.linalg.norm(q, axis=1),
            4 * np.pi * sine,
            out=energy,
            where=sine > 0,
        )
        energy.setflags(write=False)
        return energy

    @property
    def reflections(self):
        """Return an immutable notebook Table of aligned inputs/predictions.

        ``kept`` marks the reflections in the reported fit, and
        ``initial_angular_residual_deg`` is NaN when no cutoff was configured.
        """
        data = self.measurements
        initial = self.initial_angular_residual_deg
        return _reflection_table(
            peak_index=data.peak_indices,
            hkl=data.hkl,
            measured_xy=data.xy,
            predicted_xy=self.predicted_xy,
            measured_qhat=data.qhat,
            predicted_qhat=self.predicted_qhat,
            angular_residual_deg=self.angular_residual_deg,
            initial_angular_residual_deg=(
                np.full(len(data.hkl), np.nan) if initial is None else initial
            ),
            predicted_energy_kev=self.predicted_energy_kev,
            kept=self.kept,
        )


def _rms(values):
    return float(np.sqrt(np.mean(values**2))) if len(values) else np.nan


def _reflection_table(
    *,
    peak_index,
    hkl,
    measured_xy,
    predicted_xy,
    measured_qhat,
    predicted_qhat,
    angular_residual_deg,
    initial_angular_residual_deg,
    predicted_energy_kev,
    kept,
):
    from lauelab.visualization.tables import Table

    columns = {
        "peak_index": peak_index,
        "kept": kept,
        "angular_residual_deg": angular_residual_deg,
        "initial_angular_residual_deg": initial_angular_residual_deg,
        "predicted_energy_kev": predicted_energy_kev,
    }
    for i, name in enumerate(("h", "k", "l")):
        columns[name] = hkl[:, i]
    for i, name in enumerate(("x", "y")):
        columns[f"measured_{name}_px"] = measured_xy[:, i]
        columns[f"predicted_{name}_px"] = predicted_xy[:, i]
        columns[f"residual_{name}_px"] = predicted_xy[:, i] - measured_xy[:, i]
    for i, name in enumerate("xyz"):
        columns[f"measured_qhat_{name}"] = measured_qhat[:, i]
        columns[f"predicted_qhat_{name}"] = predicted_qhat[:, i]
    return Table(columns)
