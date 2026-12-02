# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Columnar reader of strain-results files, format version 2."""

from __future__ import annotations

from collections import OrderedDict
import json
import operator
from pathlib import Path

import h5py
import numpy as np

from lauelab._hdf5 import check_format_version
from lauelab.indexing.errors import InputError
from . import _factor as factor
from . import _layout as layout
from ._inputs import StrainReflections, _provenance
from ._models import StrainResult, _reflection_table
from ._tensor import _FRAMES, COORDINATES, _mask, _matrix, _strains


def _check_columns(results, reflections, *, n_parameters, cutoff):
    """Check row-count, CSR, status and success rules on stored columns."""
    n = len(results["status"])
    offsets = np.asarray(results["reflection_offsets"])
    n_input = np.asarray(results["n_reflections_input"])
    n_kept = np.asarray(results["n_reflections_kept"])
    kept = np.asarray(reflections["kept"])
    if (
        offsets.shape != (n + 1,)
        or offsets[0] != 0
        or np.any(np.diff(offsets) < 0)
        or offsets[-1] != len(kept)
        or not np.array_equal(np.diff(offsets), n_input)
    ):
        raise InputError(
            "reflection_offsets must start at 0, increase to the reflection "
            "count and agree with n_reflections_input"
        )
    if np.any((kept != 0) & (kept != 1)) or np.any(
        (results["trim_skipped"] != 0) & (results["trim_skipped"] != 1)
    ):
        raise InputError("kept and trim_skipped must be 0 or 1")
    counts = np.concatenate([[0], np.cumsum(kept, dtype=np.int64)])
    if not np.array_equal(counts[offsets[1:]] - counts[offsets[:-1]], n_kept):
        raise InputError("n_reflections_kept disagrees with the kept reflections")
    status = np.asarray(results["status"])
    if np.any((status < 0) | (status >= len(layout.STATUSES))):
        raise InputError("status contains an unknown code")
    rows = np.asarray(results["source_pattern_row"])
    frame_index = np.asarray(results["frame_index"])
    pattern_index = np.asarray(results["pattern_index"])
    if (
        np.any(rows < 0)
        or len(np.unique(rows)) != n
        or np.any(frame_index < 0)
        or np.any(pattern_index < 0)
    ):
        raise InputError(
            "frame_index and pattern_index must be nonnegative and "
            "source_pattern_row unique and nonnegative"
        )
    if n > 1:
        order = np.lexsort((pattern_index, frame_index))
        same_pair = (frame_index[order][1:] == frame_index[order][:-1]) & (
            pattern_index[order][1:] == pattern_index[order][:-1]
        )
        if np.any(same_pair):
            raise InputError(
                "each parent (frame_index, pattern_index) may appear at most once"
            )
    rank = np.asarray(results["rank"])
    if np.any(np.asarray(results["n_parameters"]) != n_parameters) or np.any(
        (rank < 0) | (rank > n_parameters)
    ):
        raise InputError("n_parameters/rank disagree with the fit mask")
    trimmed = np.asarray(results["trim_skipped"]) != 0
    if np.any(trimmed & (n_kept != n_input)) or (
        not cutoff and (trimmed.any() or not kept.all())
    ):
        raise InputError("cutoff flags disagree with the kept reflections")
    success = status == layout.STATUS_CODES["converged"]
    for name in ("tensor_beamline", "tensor_crystal"):
        tensor = np.asarray(results[name]).reshape(n, 9)
        if not np.isfinite(tensor[success]).all() or not np.isnan(tensor[~success]).all():
            raise InputError(f"{name} must be finite for converged fits and NaN otherwise")
    if (
        np.any(2 * n_kept[success] <= n_parameters)
        or np.any(rank[success] != n_parameters)
        or not np.isfinite(np.asarray(results["rms_error_deg"])[success]).all()
    ):
        raise InputError("converged fits need redundant reflections, full rank and finite errors")


def _frame_id_value(value):
    """Return a stored frame ID as the str or int that provenance records."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, str):
        return str(value)
    return int(value)


def _equal_number(recorded, stored):
    """Return whether a provenance number (None for NaN) equals a stored float."""
    if recorded is None:
        return bool(np.isnan(stored))
    return (
        isinstance(recorded, (int, float))
        and not isinstance(recorded, bool)
        and float(recorded) == stored
    )


def _check_selection(selection, frame_id, frame_index, pattern_index, row, position, depth):
    """Check one fit's parent columns against its recorded selection.

    ``frame_pattern_rows`` is the parent's ``[first, stop)`` pattern rows of
    the frame, so the pattern's row is ``first + pattern_index``.
    """
    rows = selection.get("frame_pattern_rows")
    recorded = selection.get("sample_position")
    valid = (
        "depth" in selection
        and factor.same(selection.get("frame_id"), frame_id)
        and factor.same(selection.get("frame_index"), int(frame_index))
        and factor.same(selection.get("source_pattern_row"), int(row))
        and isinstance(recorded, list)
        and len(recorded) == 3
        and all(_equal_number(a, b) for a, b in zip(recorded, position))
        and _equal_number(selection["depth"], depth)
        and isinstance(rows, list)
        and len(rows) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in rows)
        and 0 <= rows[0]
        and rows[0] + int(pattern_index) == int(row) < rows[1]
    )
    if not valid:
        raise InputError(
            f"parent frame and pattern columns of source pattern row {int(row)} "
            "disagree with its recorded selection"
        )


def _check_frames(frame_index, frame_id, positions, depths):
    """Check that each parent frame has one frame ID, position and depth, and the reverse."""
    frame_index = np.asarray(frame_index)
    if not len(frame_index):
        return
    ids = np.unique(np.asarray(frame_id), return_inverse=True)[1].reshape(-1)

    def adjacent(primary, secondary):
        order = np.lexsort((secondary, primary))
        same = primary[order][1:] == primary[order][:-1]
        return order, same, secondary[order][1:] != secondary[order][:-1]

    order, same, differ = adjacent(frame_index, ids)
    position, depth = np.asarray(positions)[order], np.asarray(depths)[order]
    agree = np.all(
        np.isclose(position[1:], position[:-1], rtol=0, atol=0, equal_nan=True), axis=1
    ) & np.isclose(depth[1:], depth[:-1], rtol=0, atol=0, equal_nan=True)
    _, same_id, differ_frame = adjacent(ids, frame_index)
    if np.any(same & (differ | ~agree)) or np.any(same_id & differ_frame):
        raise InputError(
            "each parent frame must have one frame_id, sample position and depth"
        )


def _text(dataset):
    if dataset.shape != () or h5py.check_string_dtype(dataset.dtype) is None:
        raise InputError(f"{dataset.name} must be a scalar UTF-8 string")
    return dataset.asstr()[()]


def _attribute(group, name, kind):
    value = group.attrs.get(name)
    if isinstance(value, np.generic):
        value = value.item()
    if kind is str:
        valid = isinstance(value, str)
    elif kind is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not valid:
        raise InputError(f"{group.name} attribute {name!r} is missing or invalid")
    return value


def _dataset(group, name, dtype, shape, attrs):
    if name not in group:
        raise InputError(f"{group.name}/{name} is missing")
    data = group[name]
    if not isinstance(data, h5py.Dataset) or data.shape != shape:
        raise InputError(f"{data.name} must have shape {shape}")
    if dtype is layout.STATUS_TYPE:
        valid = h5py.check_enum_dtype(data.dtype) == layout.STATUS_CODES
    elif isinstance(dtype, np.dtype) and dtype.kind == "O":
        valid = h5py.check_string_dtype(data.dtype) is not None
    else:
        valid = data.dtype == np.dtype(dtype)
    units = attrs.get("units")
    component = attrs.get("component_units")
    stored = data.attrs.get("component_units")
    if (
        not valid
        or data.attrs.get("units") != units
        or (component is None) != (stored is None)
        or (
            component is not None
            and np.asarray(stored).astype(str).tolist() != list(component)
        )
    ):
        raise InputError(f"{data.name} has an invalid dtype or units")
    return data


class StrainDataset:
    """Read-only columnar view of a strain-results file, format version 2.

    Open with :meth:`open`; use it as a context manager or call
    :meth:`close`. Opening checks the layout, units, reflection offsets,
    status rules and the shared settings with whole-column reads, without
    building results. Column
    properties return read-only NumPy arrays in file row order, one row per
    fit; each column is read on first access and cached.

    Attributes
    ----------
    path : pathlib.Path
        Opened file.
    coordinates : str
        Frame of each result's ``tensor``; ``tensors()`` gives any frame.
    source : dict
        ``/source`` attributes: indexing file path, SHA-256, format, method,
        centroid dtype and, for a Crystal reference, its name, space group
        and setting.
    fit : dict
        ``fit_mask``, ``max_nfev``, ``condition_limit``, ``max_residual_deg``
        (None when no cutoff), ``min_reflections`` (None when unset) and
        ``cutoff_policy``.
    reference_cell : numpy.ndarray
        Reference a, b, c in nm and alpha, beta, gamma in degrees, ``(6,)``.
    reference_reciprocal : numpy.ndarray
        Reference reciprocal rows a*, b*, c*, 1/nm including 2π, ``(3, 3)``.
    geometry_xml : str or None
        Geometry XML of most fits (a fit with another one records its own),
        or None when not stored once.
    """

    def __init__(self, file, path):
        self._file = file
        self.path = path
        self._cache = {}
        try:
            self._verify()
        except (KeyError, TypeError, ValueError) as error:
            raise InputError(f"invalid strain results file {path}: {error}") from error

    @classmethod
    def open(cls, path):
        """Open and check a version-2 strain-results file.

        Parameters
        ----------
        path : str or pathlib.Path
            File written by ``save_strain_results(..., version=2)`` or
            ``StrainRefiner.refine_scan``.

        Returns
        -------
        StrainDataset
            Open reader; close it when finished.

        Raises
        ------
        lauelab.indexing.InputError
            Another format or version, or a structural defect.
        OSError
            The file cannot be opened as HDF5.
        """
        path = Path(path)
        file = h5py.File(path, "r")
        try:
            return cls(file, path)
        except BaseException:
            file.close()
            raise

    def close(self):
        """Close the file; cached columns stay readable."""
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def __len__(self):
        return self._count

    def __repr__(self):
        return (
            f"StrainDataset(path={str(self.path)!r}, count={self._count}, "
            f"coordinates={self.coordinates!r})"
        )

    def _verify(self):
        file = self._file
        if check_format_version(
            file, format_name=layout.FORMAT, supported_versions=layout.SUPPORTED_VERSIONS
        ) != 2:
            raise InputError("StrainDataset reads format version 2")
        for name, value in layout.ROOT_ATTRIBUTES.items():
            if _attribute(file, name, str) != value:
                raise InputError(f"unsupported {name} {file.attrs[name]!r}")
        self.coordinates = _attribute(file, "result_coordinates", str)
        if self.coordinates not in COORDINATES:
            raise InputError("result_coordinates is not a known frame")
        n = self._count = _attribute(file, "count", int)
        if n < 0:
            raise InputError("count must be nonnegative")
        source, fit = file["source"], file["fit"]
        self.source = {
            name: value.item() if isinstance(value, np.generic) else value
            for name, value in source.attrs.items()
        }
        for name in ("indexing_format", "indexing_sha256", "indexing_path"):
            _attribute(source, name, str)
        _attribute(source, "indexing_version", int)
        max_residual = _attribute(fit, "max_residual_deg", float)
        min_reflections = _attribute(fit, "min_reflections", int)
        self.fit = {
            "fit_mask": _mask(_attribute(fit, "fit_mask", str))[1],
            "max_nfev": _attribute(fit, "max_nfev", int),
            "condition_limit": float(_attribute(fit, "condition_limit", float)),
            "max_residual_deg": None if np.isnan(max_residual) else float(max_residual),
            "min_reflections": min_reflections or None,
            "cutoff_policy": _attribute(fit, "cutoff_policy", str),
        }
        if self.fit["cutoff_policy"] != layout.CUTOFF_POLICY:
            raise InputError("unsupported cutoff_policy")
        cutoff = self.fit["max_residual_deg"] is not None
        self.reference_cell = _readonly(
            _dataset(source, "reference_cell", "<f8", (6,), {"component_units": layout.CELL_UNITS})[...]
        )
        self.reference_reciprocal = _readonly(
            _matrix(
                _dataset(source, "reference_reciprocal", "<f8", (3, 3), {"units": "1/nm"})[...],
                "reference_reciprocal",
            )
        )
        self.geometry_xml = (
            _text(source["geometry_xml"]) if "geometry_xml" in source else None
        )
        results, reflections = file["results"], file["reflections"]
        specs = dict(layout.RESULTS)
        if self.coordinates in ("sample", "xhf"):
            specs["tensor_requested"] = layout.TENSOR_REQUESTED
        elif "tensor_requested" in results:
            raise InputError("tensor_requested is stored only for sample or xhf results")
        self._results = {}
        for name, (dtype, shape, attrs) in specs.items():
            if name == "frame_id":
                data = results[name]
                text = h5py.check_string_dtype(data.dtype) is not None
                dtype = layout.UTF8 if text else "<i4"
            rows = n + 1 if name == "reflection_offsets" else n
            self._results[name] = _dataset(results, name, dtype, (rows,) + shape, attrs)
        self._text_ids = h5py.check_string_dtype(self._results["frame_id"].dtype) is not None
        m = len(reflections["kept"])
        specs = dict(layout.REFLECTIONS)
        if cutoff:
            specs["initial_angular_residual_deg"] = layout.INITIAL_RESIDUAL
        elif "initial_angular_residual_deg" in reflections:
            raise InputError("initial_angular_residual_deg is stored only with a cutoff")
        self._reflections = {
            name: _dataset(reflections, name, dtype, (m,) + shape, attrs)
            for name, (dtype, shape, attrs) in specs.items()
        }
        self._verify_provenance(file["provenance"], n)
        columns = {
            name: self._results[name][...]
            for name in (
                "status",
                "reflection_offsets",
                "n_reflections_input",
                "n_reflections_kept",
                "trim_skipped",
                "source_pattern_row",
                "frame_index",
                "pattern_index",
                "n_parameters",
                "rank",
                "tensor_beamline",
                "tensor_crystal",
                "rms_error_deg",
            )
        }
        _check_columns(
            columns,
            {"kept": self._reflections["kept"][...]},
            n_parameters=3 + int(_mask(self.fit["fit_mask"])[0].sum()),
            cutoff=cutoff,
        )
        self._offsets = columns["reflection_offsets"]
        if not np.array_equal(np.unique(columns["frame_index"]), self._frames):
            raise InputError("provenance/frame_index must list the parent frames of the fits")

    def _verify_provenance(self, group, n):
        f = self._frame_count = len(group["frame_index"])
        self._provenance = {}
        for name, (dtype, shape, attrs) in layout.PROVENANCE.items():
            rows = {"result": (n,), "frame": (f,)}.get((attrs.get("axes") or [None])[0], ())
            self._provenance[name] = _dataset(group, name, dtype, rows + shape, attrs)
        common = {
            name: _provenance(_text(self._provenance[name]))
            for name in ("measurement_common_json", "selection_common_json", "fit_common_json")
        }
        for name, value in common.items():
            factor.reject_reserved(value, name)
        if "geometry_xml" in common["measurement_common_json"] and self.geometry_xml is not None:
            raise InputError("geometry_xml is stored twice")
        if self.geometry_xml is not None:
            common["measurement_common_json"]["geometry_xml"] = self.geometry_xml
        self._measurement_common = common["measurement_common_json"]
        self._selection_common = common["selection_common_json"]
        self._fit_common = common["fit_common_json"]
        self._frames = self._provenance["frame_index"][...]
        if np.any(np.diff(self._frames) <= 0):
            raise InputError("provenance/frame_index must be unique and ascending")
        self._frame_cache = OrderedDict()
        self._frame_texts = None
        fit, source = self._file["fit"], self._file["source"]
        # Provenance values that the /fit and /source facts state once.
        self._expected_fit = {
            "coordinates": self.coordinates,
            "fit_mask": fit.attrs["fit_mask"],
            "max_nfev": self.fit["max_nfev"],
            "condition_limit": self.fit["condition_limit"],
            "max_residual_deg": self.fit["max_residual_deg"],
            "min_reflections": self.fit["min_reflections"],
            "cutoff_policy": self.fit["cutoff_policy"],
            "reference_parameters_nm_deg": self.reference_cell.tolist(),
            "reference_name": self.source.get("crystal_name"),
            "reference_space_group": self.source.get("space_group"),
            "reference_setting": self.source.get("setting"),
        }
        self._expected_source = {
            "kind": "hdf5",
            "path": self.source["indexing_path"],
            "sha256": self.source["indexing_sha256"],
            "format": self.source["indexing_format"],
            "version": self.source["indexing_version"],
            "centroid_dtype": self.source.get("centroid_source_dtype"),
            "indexing_method": self.source.get("indexing_method"),
        }
        self._check_header(self._measurement_common, self._fit_common, partial=True)

    def _check_header(self, measurement, fit, *, partial=False):
        """Check provenance against the file's /fit and /source facts.

        ``partial`` checks only the keys present, for the shared defaults.
        """
        source = measurement.get("source")
        if not partial or source is not None:
            if not isinstance(source, dict) or any(
                not _matches(source.get(k), v) for k, v in self._expected_source.items()
            ):
                raise InputError("measurement provenance source disagrees with /source")
        for name, expected in self._expected_fit.items():
            if partial and name not in fit:
                continue
            if name not in fit or not _matches(fit[name], expected):
                raise InputError(f"fit provenance {name} disagrees with /fit or /source")

    def _frame_defaults(self, frame_index):
        """Return the selection defaults of one parent frame."""
        cache = self._frame_cache
        if frame_index in cache:
            cache.move_to_end(frame_index)
            return cache[frame_index]
        row = int(np.searchsorted(self._frames, frame_index))
        if row == len(self._frames) or self._frames[row] != frame_index:
            raise InputError(f"frame {frame_index} has no frame_selection_json row")
        texts = self._frame_texts
        text = (
            texts[row]
            if texts is not None
            else self._provenance["frame_selection_json"].asstr()[row]
        )
        value = factor.merge(self._selection_common, _provenance(text), "frame selection")
        cache[frame_index] = value
        if len(cache) > 4096:
            cache.popitem(last=False)
        return value

    def _column(self, name):
        if name not in self._cache:
            data = self._results[name]
            text = h5py.check_string_dtype(data.dtype) is not None
            self._cache[name] = _readonly(data.asstr()[...] if text else data[...])
        return self._cache[name]

    @property
    def frame_index(self):
        """Zero-based rows of the parent frames, int32 ``(n,)``."""
        return self._column("frame_index")

    @property
    def frame_id(self):
        """Parent frame IDs, int32 or object array of str ``(n,)``."""
        return self._column("frame_id")

    @property
    def pattern_index(self):
        """Pattern ranks in their frames, int16 ``(n,)``."""
        return self._column("pattern_index")

    @property
    def source_pattern_row(self):
        """Rows of the patterns in the parent ``/patterns`` datasets, int64 ``(n,)``."""
        return self._column("source_pattern_row")

    @property
    def sample_positions(self):
        """Sample positions of the parent frames in µm, ``(n, 3)``."""
        return self._column("sample_positions")

    @property
    def depths(self):
        """Stored depths of the parent frames in µm, ``(n,)``; NaN when unavailable."""
        return self._column("depths")

    @property
    def status(self):
        """Fit outcomes as strings, ``(n,)``."""
        if "status_names" not in self._cache:
            names = np.array(layout.STATUSES)[self._column("status")]
            self._cache["status_names"] = _readonly(names)
        return self._cache["status_names"]

    @property
    def success(self):
        """True for converged fits, ``(n,)``."""
        return _readonly(self._column("status") == layout.STATUS_CODES["converged"])

    @property
    def message(self):
        """Optimizer or input-error messages, object array of str ``(n,)``."""
        return self._column("message")

    def tensors(self, coordinates="beamline"):
        """Return deviatoric strain tensors, ``(n, 3, 3)``, NaN for failed fits.

        Parameters
        ----------
        coordinates : str
            ``"beamline"`` (default), ``"crystal"``, ``"xhf"`` or ``"sample"``.
            Beamline and crystal components are stored; XHF and sample
            components are the stored requested tensor when the file's
            coordinates match, else the fixed preset applied to the beamline
            tensor.
        """
        if coordinates not in COORDINATES:
            raise InputError(f"coordinates must be one of {COORDINATES}")
        if coordinates in ("beamline", "crystal"):
            return self._column(f"tensor_{coordinates}")
        if coordinates == self.coordinates:
            return self._column("tensor_requested")
        frame = _FRAMES[coordinates]
        tensor = frame @ self._column("tensor_beamline") @ frame.T
        return _readonly((tensor + tensor.swapaxes(-1, -2)) / 2)

    @property
    def principal_strains(self):
        """Principal strains ``[min, mid, max]``, ``(n, 3)``; NaN for failed fits."""
        return self._column("principal_strains")

    @property
    def max_shear_strain(self):
        """Half the principal-strain range, tensor shear, ``(n,)``."""
        values = self.principal_strains
        return _readonly(0.5 * (values[:, 2] - values[:, 0]))

    @property
    def von_mises_strain(self):
        """LaueGo ``sqrt(1.5 * sum(E_dev**2))``, ``(n,)``; NaN for failed fits."""
        return self._column("von_mises_strain")

    @property
    def rotation(self):
        """Fitted canonical-cell rotations, ``(n, 3, 3)``."""
        return self._column("rotation")

    @property
    def reciprocal(self):
        """Refined reciprocal rows in 1/nm including 2π, ``(n, 3, 3)``."""
        return self._column("reciprocal")

    @property
    def cell_parameters(self):
        """Refined a, b, c in nm and alpha, beta, gamma in degrees, ``(n, 6)``."""
        return self._column("cell_parameters")

    @property
    def rms_error_deg(self):
        """RMS angular error over all input reflections in degrees, ``(n,)``."""
        return self._column("rms_error_deg")

    @property
    def rms_kept_error_deg(self):
        """RMS angular error over the kept reflections in degrees, ``(n,)``."""
        return self._column("rms_kept_error_deg")

    @property
    def condition_number(self):
        """Joint Jacobian condition numbers, ``(n,)``; infinity when unavailable."""
        return self._column("condition_number")

    @property
    def n_reflections_input(self):
        """Prepared input reflections per fit, ``(n,)``."""
        return self._column("n_reflections_input")

    @property
    def n_reflections_kept(self):
        """Reflections in each reported fit, ``(n,)``."""
        return self._column("n_reflections_kept")

    @property
    def trim_skipped(self):
        """True where the cutoff guardrail kept every reflection, ``(n,)``."""
        return _readonly(self._column("trim_skipped").astype(bool))

    def _row(self, i):
        i = operator.index(i)
        if not -self._count <= i < self._count:
            raise IndexError(f"result {i} is out of range for {self._count} results")
        return i % self._count if self._count else i

    def reflections(self, i):
        """Return the reflection table of result ``i``.

        The columns are those of ``StrainResult.reflections``, read from one
        slice of each reflection dataset.
        """
        i = self._row(i)
        a, b = (int(x) for x in self._offsets[i : i + 2])
        data = {name: values[a:b] for name, values in self._reflections.items()}
        return _reflection_table(
            peak_index=data["peak_index"],
            hkl=data["hkl"],
            measured_xy=data["measured_xy"],
            predicted_xy=data["predicted_xy"],
            measured_qhat=data["measured_qhat"],
            predicted_qhat=data["predicted_qhat"],
            angular_residual_deg=data["angular_residual_deg"],
            initial_angular_residual_deg=data.get(
                "initial_angular_residual_deg", np.full(b - a, np.nan)
            ),
            predicted_energy_kev=data["predicted_energy_kev"],
            kept=data["kept"].astype(bool),
        )

    def result(self, i):
        """Return result ``i`` as a fully validated StrainResult.

        The result is checked as StrainResult checks it, and its stored map
        columns, reflection energies, parent rows and provenance are checked
        against it and against the file's /fit and /source facts.

        Raises
        ------
        lauelab.indexing.InputError
            The stored values disagree with each other.
        """
        i = self._row(i)
        return next(self._iter_results(i, i + 1))

    def _iter_results(self, start, stop, batch=4096):
        """Yield validated results of rows ``start`` to ``stop - 1``, reading in batches."""
        rows = (
            *(("measurement_row_json", "fit_row_json")),
            *factor.FIT_TYPED,
        )
        for a in range(start, stop, batch):
            b = min(a + batch, stop)
            lo, hi = int(self._offsets[a]), int(self._offsets[b])
            results = {name: data[a:b] for name, data in self._results.items()}
            reflections = {name: data[lo:hi] for name, data in self._reflections.items()}
            provenance = {
                name: (
                    self._provenance[name].asstr()[a:b]
                    if name.endswith("_json")
                    else self._provenance[name][a:b]
                )
                for name in rows
            }
            for i in range(b - a):
                x, y = int(self._offsets[a + i]) - lo, int(self._offsets[a + i + 1]) - lo
                yield self._build(
                    {name: column[i] for name, column in results.items()},
                    {name: column[x:y] for name, column in reflections.items()},
                    {name: column[i] for name, column in provenance.items()},
                )

    def _build(self, results, reflections, provenance):
        try:
            frame_id = _frame_id_value(results["frame_id"])
            frame_index = int(results["frame_index"])
            measurement = _provenance(provenance["measurement_row_json"])
            selection = measurement.pop("selection", {})
            measurement = factor.merge(
                {
                    **self._measurement_common,
                    **factor.measurement_derived(
                        reflections["measured_xy"], results["depths"]
                    ),
                },
                measurement,
                "measurement",
            )
            measurement["selection"] = factor.merge(
                {
                    **self._frame_defaults(frame_index),
                    **factor.selection_derived(
                        frame_id,
                        frame_index,
                        results["source_pattern_row"],
                        results["sample_positions"],
                        results["depths"],
                        reflections["peak_index"],
                    ),
                },
                selection,
                "selection",
            )
            fit = _provenance(provenance["fit_row_json"])
            derived = factor.fit_derived(results["initial_reciprocal"])
            typed_present = set()
            for name in factor.FIT_TYPED:
                value = np.asarray(provenance[name])
                if np.isfinite(value).all():
                    if name in fit:
                        raise InputError(f"fit provenance {name} is stored twice")
                    derived[name] = value.tolist()
                    typed_present.add(name)
                elif not np.isnan(value).all():
                    raise InputError(f"provenance/{name} must be finite or NaN")
            absent = fit.get(layout.ABSENT)
            if isinstance(absent, list) and any(
                isinstance(key, str) and key in typed_present for key in absent
            ):
                raise InputError(
                    "fit provenance cannot mark a stored typed provenance value absent"
                )
            fit = factor.merge({**self._fit_common, **derived}, fit, "fit")
            _check_selection(
                measurement["selection"],
                frame_id,
                frame_index,
                results["pattern_index"],
                results["source_pattern_row"],
                results["sample_positions"],
                results["depths"],
            )
            self._check_header(measurement, fit)
            initial = results["initial_reciprocal"]
            data = StrainReflections(
                reflections["measured_qhat"],
                reflections["hkl"],
                None if np.isnan(initial).all() else initial,
                reflections["measured_xy"],
                reflections["peak_index"],
                frame_id,
                int(results["pattern_index"]),
                # Parsed and merged JSON needs no conversion.
                json.dumps(measurement, sort_keys=True, allow_nan=False),
            )
            tensor = {"beamline": "tensor_beamline", "crystal": "tensor_crystal"}.get(
                self.coordinates, "tensor_requested"
            )
            message = results["message"]
            result = StrainResult(
                layout.STATUSES[int(results["status"])],
                message.decode() if isinstance(message, bytes) else str(message),
                self.coordinates,
                self.fit["fit_mask"],
                results[tensor],
                results["reciprocal"],
                self.reference_reciprocal,
                results["rotation"],
                results["cell_parameters"],
                results["working_cell_parameters"],
                data,
                reflections["predicted_qhat"],
                reflections["predicted_xy"],
                reflections["angular_residual_deg"],
                int(results["n_parameters"]),
                int(results["rank"]),
                float(results["condition_number"]),
                int(results["nfev"]),
                json.dumps(fit, sort_keys=True, allow_nan=False),
                kept=reflections["kept"].astype(bool),
                trim_skipped=bool(results["trim_skipped"]),
                initial_angular_residual_deg=reflections.get("initial_angular_residual_deg"),
            )
            _check_derived(result, results, reflections)
            return result
        except (KeyError, TypeError, ValueError) as error:
            raise InputError(f"invalid strain result in {self.path}: {error}") from error

    def _check_whole_file(self):
        """Check the parent-frame columns of every row together."""
        _check_frames(
            self._results["frame_index"][...],
            [_frame_id_value(x) for x in self._column("frame_id")],
            self._results["sample_positions"][...],
            self._results["depths"][...],
        )

    def _all_results(self):
        """Yield every validated result, reading each column in batches."""
        self._check_whole_file()
        # The frame rows are read once; parsed frames stay in a bounded cache.
        self._frame_texts = self._provenance["frame_selection_json"].asstr()[...]
        try:
            yield from self._iter_results(0, self._count)
        finally:
            self._frame_texts = None

    def _results_list(self):
        """Return every validated result."""
        return list(self._all_results())

    def validate_strict(self):
        """Rebuild and check every result as ``result(i)`` does; return None.

        This repeats each fit's numerical consistency checks (lattice,
        rotation, tensor, predictions, cutoff), checks every stored derived
        column and parent row against it, and is much slower than opening.
        Results are built in batches and not retained.
        """
        for _ in self._all_results():
            pass


def _matches(value, expected):
    """Return whether a provenance value states a /fit or /source fact."""
    if expected is None:
        return value is None or value == ""
    if isinstance(expected, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool) and value == expected
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(
            _matches(a, b) for a, b in zip(value, expected)
        )
    return type(value) is type(expected) and value == expected


def _check_derived(result, results, reflections):
    """Check stored map and reflection columns against the result they summarize.

    The tolerances admit only the floating-point differences of another
    machine's linear algebra.
    """
    frames = ["beamline", "crystal"]
    if "tensor_requested" in results:
        frames.append(result.coordinates)
    if result.success:
        tensors = _strains(result.reciprocal, result.reference_reciprocal, frames)
    else:
        tensors = dict.fromkeys(frames, np.full((3, 3), np.nan))
    tensors["requested"] = tensors[frames[-1]]
    checks = [
        ("tensor_beamline", results, tensors["beamline"], 1e-13, 0),
        ("tensor_crystal", results, tensors["crystal"], 1e-13, 0),
        ("principal_strains", results, result.principal_strains, 1e-13, 0),
        ("von_mises_strain", results, result.von_mises_strain, 1e-13, 0),
        ("rms_error_deg", results, result.rms_error_deg, 0, 1e-12),
        ("rms_kept_error_deg", results, result.rms_kept_error_deg, 0, 1e-12),
        ("predicted_energy_kev", reflections, result.predicted_energy_kev, 0, 1e-12),
    ]
    if "tensor_requested" in results:
        checks.append(("tensor_requested", results, tensors["requested"], 1e-13, 0))
    for name, stored, expected, atol, rtol in checks:
        stored = np.asarray(stored[name], dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            close = np.abs(stored - expected) <= atol + rtol * np.abs(expected)
        if not (close | (np.isnan(stored) & np.isnan(expected))).all():
            raise InputError(f"stored {name} disagrees with the fit it summarizes")
    if (
        int(results["n_reflections_input"]) != result.n_reflections_input
        or int(results["n_reflections_kept"]) != result.n_reflections_kept
    ):
        raise InputError("stored reflection counts disagree with the fit")


def _readonly(values):
    values = np.array(values, copy=True)
    values.setflags(write=False)
    return values
