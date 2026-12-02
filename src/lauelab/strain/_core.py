# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Independent deviatoric refinement with explicit scientific configuration."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from lauelab.indexing import Geometry, InputError
from ._inputs import (
    StrainReflections,
    _Source,
    _index,
    _json,
    _pixel_predictions,
    prepare_reflections,
)
from ._layout import CUTOFF_POLICY
from ._models import StrainResult
from ._tensor import (
    _canonical,
    _cell_parameters,
    _coordinates,
    _mask,
    _normalize,
    _orientation,
    _reference,
    _strain,
)


def _controls(max_nfev, condition_limit):
    max_nfev = _index(max_nfev, "max_nfev")
    if max_nfev == 0:
        raise InputError("max_nfev must be positive")
    if (
        isinstance(condition_limit, (bool, np.bool_))
        or not isinstance(condition_limit, Real)
        or not np.isfinite(condition_limit)
        or condition_limit <= 1
    ):
        raise InputError("condition_limit must be finite and greater than one")
    return max_nfev, float(condition_limit)


def _cutoff(max_residual_deg, min_reflections):
    if max_residual_deg is not None:
        if (
            isinstance(max_residual_deg, (bool, np.bool_))
            or not isinstance(max_residual_deg, Real)
            or not np.isfinite(max_residual_deg)
            or max_residual_deg < 0
        ):
            raise InputError("max_residual_deg must be None or finite and nonnegative")
        max_residual_deg = float(max_residual_deg)
    if min_reflections is not None:
        min_reflections = _index(min_reflections, "min_reflections")
        if min_reflections == 0:
            raise InputError("min_reflections must be None or a positive integer")
    return max_residual_deg, min_reflections


def _settings(
    reference,
    mask,
    coordinates,
    max_nfev,
    condition_limit,
    max_residual_deg,
    min_reflections,
):
    """Return the effective configuration recorded in every fit's provenance."""
    parameters, _ = _reference(reference)
    return {
        "measure": "deviatoric Biot stretch",
        "scale": "reference volume",
        "objective": "uniform unit-direction chord least squares",
        "reference_parameters_nm_deg": parameters,
        "reference_source": getattr(reference, "source", None),
        "reference_name": getattr(reference, "name", None),
        "reference_space_group": getattr(reference, "space_group", None),
        "reference_setting": getattr(reference, "setting", None),
        "fit_mask": mask,
        "frozen_values": "reference, before volume normalization",
        "coordinates": coordinates,
        "optimizer": "scipy.optimize.least_squares/trf",
        "max_nfev": max_nfev,
        "condition_limit": condition_limit,
        "max_residual_deg": max_residual_deg,
        "min_reflections": min_reflections,
        "cutoff_policy": CUTOFF_POLICY,
        "empirical_igor_parity": "pending",
    }


def _failure(data, ref, settings, status, message):
    """Return an unsuccessful result for which no optimizer run is reported."""
    mask, text = _mask(settings["fit_mask"])
    n = len(data.hkl)
    cutoff = settings["max_residual_deg"] is not None
    provenance = {
        **settings,
        "initial_reciprocal": data.initial_reciprocal,
        "optimizer_run": False if status == "insufficient_support" else None,
    }
    if cutoff:
        provenance["cutoff_outcome"] = "initial_fit_failed"
    return StrainResult(
        status,
        message,
        settings["coordinates"],
        text,
        np.full((3, 3), np.nan),
        np.full((3, 3), np.nan),
        ref,
        np.full((3, 3), np.nan),
        np.full(6, np.nan),
        np.full(6, np.nan),
        data,
        np.full((n, 3), np.nan),
        np.full((n, 2), np.nan),
        np.full(n, np.nan),
        3 + int(mask.sum()),
        0,
        np.inf,
        0,
        _json(provenance),
        initial_angular_residual_deg=np.full(n, np.nan) if cutoff else None,
    )


def refine_deviatoric(
    qhat,
    hkl=None,
    *,
    reference,
    initial_reciprocal=None,
    fit="110111",
    coordinates="beamline",
    max_nfev=1000,
    condition_limit=1e8,
    max_residual_deg=None,
    min_reflections=None,
):
    """Refine assigned directions with Igor's uniform chord objective.

    Parameters
    ----------
    qhat : numpy.ndarray or StrainReflections
        Measured directions, shape ``(n, 3)``, normalized internally, or a
        preparation-stage result supplying all measurement arguments.
    hkl : numpy.ndarray or None
        Aligned integer Miller indices, shape ``(n, 3)``. Omit for prepared data.
    reference : lauelab.indexing.Cell or lauelab.indexing.Crystal
        Explicit unstrained reference metric; independent of the initial fit.
    initial_reciprocal : numpy.ndarray or None
        Starting reciprocal rows, shape ``(3, 3)``, 1/nm including 2π.
        Required for array inputs; omit for prepared data.
    fit : str or tuple of str
        Six binary flags or unique parameter names in a,b,c,alpha,beta,gamma
        order. Default ``"110111"`` gives five shape and three rotational
        parameters. At least one length must be held. Excluded working-cell
        values come from reference before reference-volume normalization.
    coordinates : str
        ``"beamline"`` (default), ``"crystal"``, ``"xhf"`` or ``"sample"``.
    max_nfev : int
        Maximum optimizer function evaluations, default 1000.
    condition_limit : float
        Joint dimensionless Jacobian condition bound, default 1e8; must be
        finite and greater than one. This is not an experimental error bar.
    max_residual_deg : float or None
        Angular-residual cutoff in degrees, finite and nonnegative. None
        (default) fits every reflection once. Otherwise reflections whose
        error in the fit to all reflections exceeds the cutoff are removed
        and the remaining ones are fitted once more.
    min_reflections : int or None
        Positive minimum number of kept reflections for the cutoff, default
        None. A cutoff that keeps fewer, or that keeps ``n`` with
        ``2 * n <= n_parameters``, is skipped and the fit to all reflections
        is reported with ``trim_skipped=True``.

    Returns
    -------
    StrainResult
        Owned fit evidence, including unsuccessful support/convergence
        outcomes with NaN tensors. Predictions and residuals cover every
        input reflection; ``kept`` marks those in the reported fit. No
        weighting or reassignment is performed.

    Notes
    -----
    The cutoff is applied once, to the residuals of a converged fit to all
    reflections; the second fit starts from the same initial lattice. When
    that fit fails, its status is reported with the cutoff evidence. Invalid
    inputs raise InputError or TypeError. Empirical Igor export comparisons
    remain a separate validation gate.
    """
    ref_parameters, ref = _reference(reference)
    bits, mask = _mask(fit)
    _coordinates(coordinates)
    max_nfev, condition_limit = _controls(max_nfev, condition_limit)
    max_residual_deg, min_reflections = _cutoff(max_residual_deg, min_reflections)
    settings = _settings(
        reference,
        mask,
        coordinates,
        max_nfev,
        condition_limit,
        max_residual_deg,
        min_reflections,
    )
    if isinstance(qhat, StrainReflections):
        if hkl is not None or initial_reciprocal is not None:
            raise InputError(
                "prepared reflections already supply HKLs and initial lattice"
            )
        data = qhat
    else:
        data = StrainReflections(
            qhat,
            hkl,
            initial_reciprocal,
            provenance_json=_json({"source": {"kind": "directions"}}),
        )
    if data.initial_reciprocal is None:
        raise InputError("initial_reciprocal is required for measurement refinement")
    n = len(data.hkl)
    n_parameters = 3 + int(bits.sum())
    if 2 * n <= n_parameters:
        return _failure(
            data,
            ref,
            settings,
            "insufficient_support",
            f"need 2*n_reflections > {n_parameters} free parameters; received {n}",
        )
    initial = _cell_parameters(data.initial_reciprocal)
    anchor = np.flatnonzero(~bits[:3])[0]
    initial[:3] *= ref_parameters[anchor] / initial[anchor]
    start = ref_parameters.copy()
    start[bits] = initial[bits]
    _canonical(start)  # Invalid projected starting models are explicit input errors.
    rotation0 = _orientation(data.initial_reciprocal)
    free = np.flatnonzero(bits)
    x0 = np.zeros(n_parameters)
    lower, upper = np.full(n_parameters, -np.inf), np.full(n_parameters, np.inf)
    for j, i in enumerate(free, 3):
        if i < 3:
            lower[j], upper[j] = (
                -20,
                20,
            )  # Numerical overflow guards, not a strain cutoff.
        else:
            lower[j] = np.radians(1e-6 - start[i])
            upper[j] = np.radians(180 - 1e-6 - start[i])

    def lattice(x):
        values = ref_parameters.copy()
        for j, i in enumerate(free, 3):
            values[i] = (
                start[i] * np.exp(x[j]) if i < 3 else start[i] + np.degrees(x[j])
            )
        rotation = Rotation.from_rotvec(x[:3]).as_matrix() @ rotation0
        return _canonical(values) @ rotation.T, rotation, values

    def attempt(rows):
        hkl, qhat = data.hkl[rows], data.qhat[rows]

        def residual(x):
            try:
                reciprocal, _, _ = lattice(x)
            except InputError:
                # A nonphysical trial cell is outside the model. A large residual
                # makes the trust region reject it; valid cells retain exactly the
                # unweighted direction-chord objective.
                return np.full(qhat.size, 1e3)
            predicted = hkl @ reciprocal
            predicted /= np.linalg.norm(predicted, axis=1)[:, None]
            return (predicted - qhat).ravel()

        optimized = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            jac="3-point",
            method="trf",
            x_scale="jac",
            ftol=1e-12,
            xtol=1e-12,
            gtol=1e-12,
            max_nfev=max_nfev,
        )
        candidate, rotation, working = lattice(optimized.x)
        reciprocal = _normalize(candidate, ref)
        # Predictions cover every input row, including reflections a cutoff removed.
        predicted = data.hkl @ reciprocal
        predicted /= np.linalg.norm(predicted, axis=1)[:, None]
        angles = np.degrees(
            np.arctan2(
                np.linalg.norm(np.cross(predicted, data.qhat), axis=1),
                np.sum(predicted * data.qhat, axis=1),
            )
        )
        singular = np.linalg.svd(optimized.jac, compute_uv=False)
        rank = int(
            np.sum(
                singular > singular[0] * max(optimized.jac.shape) * np.finfo(float).eps
            )
        )
        condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        status = "converged"
        if not optimized.success:
            status = "nonconverged"
        elif rank < n_parameters:
            status = "insufficient_support"
        elif condition > condition_limit:
            status = "ill_conditioned"
        return {
            "status": status,
            "optimized": optimized,
            "reciprocal": reciprocal,
            "rotation": rotation,
            "working": working,
            "predicted": predicted,
            "angles": angles,
            "rank": rank,
            "condition": condition,
        }

    def diagnostics(fit):
        optimized = fit["optimized"]
        return {
            "optimizer_success": bool(optimized.success),
            "optimizer_status": int(optimized.status),
            "optimality": float(optimized.optimality),
        }

    first = final = attempt(slice(None))
    kept = np.ones(n, dtype=bool)
    trim_skipped = False
    initial_angles = None
    extra = {}
    if max_residual_deg is not None:
        initial_angles = first["angles"]
        if first["status"] != "converged":
            extra["cutoff_outcome"] = "initial_fit_failed"
        else:
            candidates = initial_angles <= max_residual_deg
            n_candidates = int(candidates.sum())
            if candidates.all():
                extra["cutoff_outcome"] = "none_rejected"
            elif (
                n_candidates < (min_reflections or 0)
                or 2 * n_candidates <= n_parameters
            ):
                trim_skipped = True
                extra["cutoff_outcome"] = "guardrail"
            else:
                final = attempt(candidates)
                kept = candidates
                optimized = first["optimized"]
                extra["cutoff_outcome"] = "refit"
                extra["initial_fit"] = {
                    "status": first["status"],
                    "message": str(optimized.message),
                    "nfev": int(optimized.nfev),
                    "rank": first["rank"],
                    "condition_number": first["condition"],
                    "rms_error_deg": float(np.sqrt(np.mean(initial_angles**2))),
                    **diagnostics(first),
                }
    status = final["status"]
    reciprocal = final["reciprocal"]
    epsilon = (
        _strain(reciprocal, ref, coordinates)
        if status == "converged"
        else np.full((3, 3), np.nan)
    )
    provenance = {
        **settings,
        "initial_reciprocal": data.initial_reciprocal,
        "effective_initial_parameters_nm_deg": start,
        "effective_initial_rotation": rotation0,
        **diagnostics(final),
        **extra,
    }
    return StrainResult(
        status,
        str(final["optimized"].message),
        coordinates,
        mask,
        epsilon,
        reciprocal,
        ref,
        final["rotation"],
        _cell_parameters(reciprocal),
        final["working"],
        data,
        final["predicted"],
        _pixel_predictions(data, reciprocal),
        final["angles"],
        n_parameters,
        final["rank"],
        final["condition"],
        int(final["optimized"].nfev),
        _json(provenance),
        kept=kept,
        trim_skipped=trim_skipped,
        initial_angular_residual_deg=initial_angles,
    )


def _select(context, frame_ids, patterns):
    """Return selected (frame_id, rank) keys in source order."""
    if isinstance(patterns, str):
        if patterns not in ("all", "best"):
            raise InputError("patterns must be 'all', 'best' or explicit ranks")
    else:
        patterns = tuple(_index(p, "pattern") for p in patterns)
        if len(set(patterns)) != len(patterns):
            raise InputError("pattern selections must be unique")
    if frame_ids is not None:
        frame_ids = set(frame_ids)
        if not frame_ids <= set(context.frame_ids):
            raise InputError("frame selection includes an unknown frame_id")
    keys = [key for key in context.keys if frame_ids is None or key[0] in frame_ids]
    if patterns == "best":
        best = {}
        for fid, p in keys:
            best[fid] = min(best.get(fid, p), p)
        keys = [key for key in keys if best[key[0]] == key[1]]
    elif patterns != "all":
        keys = [key for key in keys if key[1] in patterns]
    return keys


class StrainRefiner:
    """Reusable strain configuration with independent results for each call.

    Parameters
    ----------
    reference : lauelab.indexing.Cell or lauelab.indexing.Crystal
        Explicit unstrained reference, independent of source indexing metadata.
    geometry : lauelab.indexing.Geometry or str or pathlib.Path or None
        Calibration for measured centroids; saved source geometry is used when
        None. Prepared directions retain their original fixed calibration.
    detector_index : int or None
        Physical detector slot, resolved from source metadata when omitted.
    fit : str or tuple of str
        Igor mask or free parameter names, default ``"110111"``.
    coordinates : str
        Result frame, default ``"beamline"``.
    max_nfev : int
        Maximum optimizer function evaluations, default 1000.
    condition_limit : float
        Numerical joint Jacobian condition bound, default 1e8.
    max_residual_deg : float or None
        One-pass angular-residual cutoff in degrees; None (default) keeps
        every reflection.
    min_reflections : int or None
        Minimum number of reflections a cutoff may keep, default None.

    Notes
    -----
    Model, frames, cutoff and numerical controls follow refine_deviatoric.
    Configuration is read-only; use replace to change it. No previous fit or
    active pattern is retained. Invalid configuration raises InputError,
    TypeError or ValueError.
    """

    _CONFIGURATION = (
        "reference",
        "geometry",
        "detector_index",
        "fit",
        "coordinates",
        "max_nfev",
        "condition_limit",
        "max_residual_deg",
        "min_reflections",
    )

    def __init__(
        self,
        reference,
        *,
        geometry=None,
        detector_index=None,
        fit="110111",
        coordinates="beamline",
        max_nfev=1000,
        condition_limit=1e8,
        max_residual_deg=None,
        min_reflections=None,
    ):
        _, self._reference_reciprocal = _reference(reference)
        _, fit = _mask(fit)
        _coordinates(coordinates)
        max_nfev, condition_limit = _controls(max_nfev, condition_limit)
        max_residual_deg, min_reflections = _cutoff(max_residual_deg, min_reflections)
        self.reference = reference
        self.geometry = (
            geometry
            if geometry is None or isinstance(geometry, Geometry)
            else Geometry(geometry)
        )
        self.detector_index = (
            None if detector_index is None else _index(detector_index, "detector_index")
        )
        if self.geometry is not None and detector_index is not None:
            self.geometry.detector(self.detector_index)
        self.fit, self.coordinates = fit, coordinates
        self.max_nfev, self.condition_limit = max_nfev, condition_limit
        self.max_residual_deg, self.min_reflections = max_residual_deg, min_reflections
        self._configured = True

    def __setattr__(self, name, value):
        if getattr(self, "_configured", False):
            raise AttributeError("strain configuration is read-only; use replace(...)")
        object.__setattr__(self, name, value)

    def __repr__(self):
        cutoff = (
            ""
            if self.max_residual_deg is None
            else f", max_residual_deg={self.max_residual_deg!r}"
        )
        return f"StrainRefiner(fit={self.fit!r}, coordinates={self.coordinates!r}{cutoff})"

    def replace(self, **changes):
        """Return an independently validated refiner with changed configuration."""
        values = {name: getattr(self, name) for name in self._CONFIGURATION}
        values.update(changes)
        return type(self)(**values)

    def refine(
        self, source, *, frame_id=None, pattern=0, peak_indices=None, depth=None
    ):
        """Return one result; malformed selected input raises an exception.

        Parameters
        ----------
        source : object
            Any source accepted by prepare_reflections, including prepared data.
        frame_id : str or int or None
            Source frame; required when the source contains multiple frames.
        pattern : int
            Nonnegative pattern rank, default zero.
        peak_indices : numpy.ndarray or None
            Original measured-peak IDs to select in source assignment order.
        depth : float or None
            Sample depth override in µm, including explicit zero.

        Returns
        -------
        StrainResult
            Independent fit result, including unsuccessful numerical outcomes.

        Notes
        -----
        Sources and selections follow prepare_reflections. Geometry is taken
        from this configuration, or from a saved source when not configured.
        The explicit reference is never replaced by source crystal metadata.
        """
        data = self._prepare(
            source,
            frame_id=frame_id,
            pattern=pattern,
            peak_indices=peak_indices,
            depth=depth,
        )
        return self._refine(data)

    def _prepare(self, source, **selection):
        raw = source.source if isinstance(source, _Source) else source
        # A preparation-stage output already fixes the measured directions and
        # calibration. Constructor defaults are not a request to reinterpret it.
        if isinstance(raw, StrainReflections):
            return prepare_reflections(source, **selection)
        return prepare_reflections(
            source,
            geometry=self.geometry,
            detector_index=self.detector_index,
            **selection,
        )

    def _settings(self):
        return _settings(
            self.reference,
            self.fit,
            self.coordinates,
            self.max_nfev,
            self.condition_limit,
            self.max_residual_deg,
            self.min_reflections,
        )

    def _refine(self, data):
        return refine_deviatoric(
            data,
            reference=self.reference,
            fit=self.fit,
            coordinates=self.coordinates,
            max_nfev=self.max_nfev,
            condition_limit=self.condition_limit,
            max_residual_deg=self.max_residual_deg,
            min_reflections=self.min_reflections,
        )

    def _refine_item(self, context, frame_id, pattern):
        """Fit one selected pattern, recording expected input errors.

        Preparation translates the malformed-input errors it recognizes to
        InputError; any other exception is a defect and propagates.
        """
        try:
            data = self._prepare(context, frame_id=frame_id, pattern=pattern)
        except InputError as error:
            provenance = {"source": context.info}
            identity = context.identity(frame_id, pattern)
            if identity:
                provenance["selection"] = identity
            data = StrainReflections(
                np.empty((0, 3)),
                np.empty((0, 3)),
                None,
                frame_id=frame_id,
                pattern_index=pattern,
                provenance_json=_json(provenance),
            )
            message = str(error)
        else:
            try:
                return self._refine(data)
            except InputError as error:
                message = str(error)
            # Unexpected solver ValueError/TypeError/RuntimeError propagate;
            # only our explicit scientific input exception is recoverable.
        return _failure(
            data, self._reference_reciprocal, self._settings(), "invalid_input", message
        )

    def refine_many(self, source, *, frame_ids=None, patterns="all"):
        """Return ordered outcomes, fitting all patterns by default.

        Parameters
        ----------
        source : object
            Any source accepted by prepare_reflections. Saved files are read once.
        frame_ids : tuple or None
            Explicit frame IDs to include; None includes all frames. Results
            retain source order independently of filter order.
        patterns : str or tuple of int
            ``"all"`` (default), ``"best"`` (lowest rank per frame), or
            explicit nonnegative ranks to include.

        Returns
        -------
        list of StrainResult
            Independent results in source frame/pattern order.

        Notes
        -----
        Expected per-pattern input
        errors are recorded as invalid_input results; unexpected/internal or
        shared-source failures propagate. No support prefilter is applied.
        Patterns are fitted serially in this process; refine_scan fits an
        indexing-results file in worker processes.
        """
        context = _Source(source, self.geometry)
        keys = _select(context, frame_ids, patterns)
        return [self._refine_item(context, fid, pattern) for fid, pattern in keys]

    def refine_scan(
        self,
        source,
        *,
        output=None,
        frame_ids=None,
        patterns="best",
        workers=1,
        chunk_size=None,
        on_progress=None,
        should_stop=None,
        overwrite=False,
    ):
        """Fit selected patterns of an indexing-results file, optionally in parallel.

        Parameters
        ----------
        source : str or pathlib.Path
            Indexing-results HDF5 file (``lauelab-indexing-results``).
        output : str or pathlib.Path or None
            Strain-results file to write in format version 2 once every
            selected pattern is fitted. None (default) writes nothing.
        frame_ids : tuple or None
            Frame IDs to include; None (default) includes all frames.
        patterns : str or tuple of int
            ``"best"`` (default, lowest rank per frame), ``"all"`` or explicit
            ranks, as in refine_many.
        workers : int
            Number of worker processes, default 1. With 1, patterns are
            fitted in this process.
        chunk_size : int or None
            Patterns per task. None chooses up to 256 so that each worker
            receives about eight tasks.
        on_progress : collections.abc.Callable or None
            Called as ``on_progress(completed, total)`` in this process after
            each finished task, with pattern counts.
        should_stop : collections.abc.Callable or None
            Polled before each task is dispatched and while tasks run, not
            after the last one finishes. Once it returns True, unstarted tasks
            are withdrawn, running tasks finish, and nothing is written.
        overwrite : bool
            Replace an existing ``output`` only when True, default False.

        Returns
        -------
        StrainScanResult
            Results in selection order, the written path and whether the run
            stopped early.

        Notes
        -----
        Results are identical for every ``workers`` and ``chunk_size``. Each
        worker loads the source and this configuration once and uses the
        geometry loaded in this process. The source is hashed once, here;
        a worker that finds it replaced or changed raises InputError.
        Expected per-pattern input errors are recorded as invalid_input
        results; other errors propagate. An existing ``output`` raises
        FileExistsError and the source file as ``output`` raises InputError
        before any fit.
        """
        from ._scan import refine_scan

        return refine_scan(
            self,
            source,
            output=output,
            frame_ids=frame_ids,
            patterns=patterns,
            workers=workers,
            chunk_size=chunk_size,
            on_progress=on_progress,
            should_stop=should_stop,
            overwrite=overwrite,
        )
