# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Explicit validated HDF5 persistence and two CSV exchange tables."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile

import h5py
import numpy as np

from lauelab._hdf5 import UTF8, check_format_version, set_units, write_root_attributes
from lauelab._publish import publish_file
from lauelab.indexing.errors import InputError
from . import _factor as factor
from . import _layout as layout
from ._dataset import (
    StrainDataset,
    _check_columns,
    _check_frames,
    _check_selection,
    _frame_id_value,
)
from ._inputs import StrainReflections, _json
from ._models import StrainResult
from ._tensor import _mask, principal_strains


def _results(results):
    values = (results,) if isinstance(results, StrainResult) else tuple(results)
    if any(not isinstance(value, StrainResult) for value in values):
        raise TypeError("results must contain StrainResult objects")
    return values


def _destination(path, values, overwrite):
    path = Path(path)
    if os.path.lexists(path) and not overwrite:
        raise FileExistsError(path)
    sources = {
        value.measurements.provenance.get("source", {}).get("path") for value in values
    }
    if any(source and Path(source).resolve() == path.resolve() for source in sources):
        raise InputError(
            "write strain results to a separate destination from indexing input"
        )
    return path


def _temporary(path):
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.name}.", suffix=".partial", dir=path.parent, delete=False
    ) as handle:
        return Path(handle.name)


def _write_array(group, name, data, units, dtype="<f8"):
    dataset = group.create_dataset(name, data=data, dtype=dtype)
    if isinstance(units, tuple):
        dataset.attrs["component_units"] = np.array(units, dtype=UTF8)
        return dataset
    return set_units(dataset, units)


def save_strain_results(results, path, *, overwrite=False, version=1):
    """Save one result or an ordered collection, including failed fits.

    Parameters
    ----------
    results : StrainResult or list of StrainResult
        A result or an ordered iterable of results, including failed fits.
    path : str or pathlib.Path
        Separate HDF5 destination. Its parent directory must exist.
    overwrite : bool
        Replace an existing destination only when True, default False.
    version : int
        Format version, 1 (default) or 2. Version 1 stores any results, one
        group per fit, but not residual-cutoff evidence. Version 2 stores
        columns for the fits of one indexing-results HDF5 file with one
        configuration, as ``StrainRefiner.refine_scan`` writes; cutoff
        results of other sources cannot be saved.

    Returns
    -------
    pathlib.Path
        Published destination.

    Notes
    -----
    Scientific arrays use float64; identities/HKL use integer or JSON string
    encodings without loss. Inputs, calibration snapshots, settings, status,
    frames and conventions are retained. The temporary file is validated before
    atomic publication. Existing destinations raise FileExistsError by default.
    Source indexing files cannot be overwritten by this writer. Version 1
    refuses results of a configured cutoff, and version 2 refuses results
    with different sources, settings or reference, with InputError.
    """
    values = _results(results)
    if version == 2:
        # Every row must share the first row's source, which _v2_tables checks.
        path = _destination(path, values[:1], overwrite)
        if not values:
            raise InputError(
                "an empty version-2 file needs its source; write it with StrainRefiner.refine_scan"
            )
        first = values[0]
        header = _header(
            first.measurements.provenance.get("source", {}),
            first.provenance,
            first.reference_reciprocal,
        )
        return _write_v2(path, values, header, overwrite=overwrite)
    if version != 1:
        raise InputError("version must be 1 or 2")
    if any(
        value.initial_angular_residual_deg is not None
        or value.trim_skipped
        or not value.kept.all()
        for value in values
    ):
        raise InputError(
            "format version 1 cannot store residual-cutoff results; format version 2 "
            "stores them only for fits of one indexing-results HDF5 file"
        )
    path = _destination(path, values, overwrite)
    temporary = _temporary(path)
    try:
        with h5py.File(temporary, "w") as target:
            write_root_attributes(
                target, format_name=layout.FORMAT, version=layout.VERSION
            )
            target.attrs["strain_measure"] = "deviatoric Biot stretch"
            target.attrs["scale_convention"] = "reference volume"
            target.attrs["shear_convention"] = "tensor"
            target.attrs["count"] = len(values)
            collection = target.create_group("results")
            for i, value in enumerate(values):
                group = collection.create_group(str(i))
                group.create_dataset(
                    "status",
                    data=layout.STATUS_CODES[value.status],
                    dtype=layout.STATUS_TYPE,
                )
                for name in layout.TEXT:
                    group.create_dataset(name, data=getattr(value, name), dtype=UTF8)
                for name in layout.DIAGNOSTICS:
                    dtype = "<f8" if name == "condition_number" else "<i8"
                    group.create_dataset(name, data=getattr(value, name), dtype=dtype)
                for name, (_, units) in layout.ARRAYS.items():
                    _write_array(group, name, getattr(value, name), units)
                data = value.measurements
                measured = group.create_group("measurements")
                for name, units, dtype in (
                    ("qhat", None, "<f8"),
                    ("hkl", None, "<i8"),
                    ("xy", "pixel", "<f8"),
                    ("peak_indices", None, "<i8"),
                ):
                    _write_array(measured, name, getattr(data, name), units, dtype)
                measured.create_dataset(
                    "frame_id_json", data=json.dumps(data.frame_id), dtype=UTF8
                )
                measured.create_dataset(
                    "provenance_json", data=data.provenance_json, dtype=UTF8
                )
                measured.create_dataset(
                    "pattern_index", data=data.pattern_index, dtype="<i8"
                )
                measured.attrs["has_initial"] = data.initial_reciprocal is not None
                _write_array(
                    measured,
                    "initial_reciprocal",
                    data.initial_reciprocal
                    if data.initial_reciprocal is not None
                    else np.full((3, 3), np.nan),
                    "1/nm",
                )
        load_strain_results(temporary)
        publish_file(temporary, path, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)
    return path


# Fit settings stored once per version-2 file; every row must agree on them.
_HEADER_SETTINGS = (
    "coordinates",
    "fit_mask",
    "max_nfev",
    "condition_limit",
    "max_residual_deg",
    "min_reflections",
    "reference_parameters_nm_deg",
    "reference_name",
    "reference_space_group",
    "reference_setting",
)


def _header(source_info, settings, reference_reciprocal):
    """Return the file-level facts of a version-2 file from one fit's records."""
    required = ("path", "sha256", "format", "version", "centroid_dtype", "frame_id_dtype")
    if source_info.get("kind") != "hdf5" or any(k not in source_info for k in required):
        raise InputError(
            "format version 2 stores fits prepared from one indexing-results HDF5 file"
        )
    settings = json.loads(_json({k: settings.get(k) for k in _HEADER_SETTINGS}))
    source = {
        "indexing_format": source_info["format"],
        "indexing_version": source_info["version"],
        "indexing_sha256": source_info["sha256"],
        "indexing_path": source_info["path"],
        "centroid_source_dtype": source_info["centroid_dtype"],
    }
    optional = {
        "indexing_method": source_info.get("indexing_method"),
        "crystal_name": settings["reference_name"],
        "space_group": settings["reference_space_group"],
        "setting": settings["reference_setting"],
    }
    source.update({k: v for k, v in optional.items() if v not in (None, "")})
    return {
        "source_info": json.loads(_json(source_info)),
        "settings": settings,
        "source": source,
        "reference_reciprocal": np.asarray(reference_reciprocal, dtype=np.float64),
    }


def _bounded(name, values, dtype):
    values = np.asarray(values)
    limits = np.iinfo(dtype)
    if values.size and (values.min() < limits.min or values.max() > limits.max):
        raise InputError(f"{name} does not fit {np.dtype(dtype).name}")
    return values.astype(dtype)


def _stack(arrays, shape, dtype=np.float64):
    if not arrays:
        return np.empty((0,) + shape, dtype=dtype)
    return np.concatenate(arrays).astype(dtype, copy=False).reshape((-1,) + shape)


def _nan(value):
    return np.nan if value is None else value


def _v2_tables(values, header):
    """Return result, reflection and provenance columns, checking consistency."""
    settings = header["settings"]
    coordinates = settings["coordinates"]
    cutoff = settings["max_residual_deg"] is not None
    fit_mask = settings["fit_mask"]
    measurements = [json.loads(v.measurements.provenance_json) for v in values]
    fits = [json.loads(v.provenance_json) for v in values]
    for value, measurement, fit in zip(values, measurements, fits):
        if (
            value.coordinates != coordinates
            or value.fit_mask != fit_mask
            or not np.array_equal(value.reference_reciprocal, header["reference_reciprocal"])
            or not factor.same(measurement.get("source"), header["source_info"])
            or any(not factor.same(fit.get(k), settings[k]) for k in _HEADER_SETTINGS)
            or fit.get("cutoff_policy") != layout.CUTOFF_POLICY
        ):
            raise InputError(
                "format version 2 stores fits of one source with one configuration and reference"
            )
        if cutoff and value.initial_angular_residual_deg is None:
            raise InputError("a cutoff result requires initial residuals")
    selections = [m.get("selection") for m in measurements]
    if any(
        not isinstance(selection, dict) or any(k not in selection for k in _IDENTITY)
        for selection in selections
    ):
        raise InputError(
            "format version 2 needs each fit's parent frame and pattern rows"
        )
    for measurement, fit in zip(measurements, fits):
        factor.reject_reserved(measurement, "measurement")
        factor.reject_reserved(measurement["selection"], "selection")
        factor.reject_reserved(fit, "fit")
    n = len(values)
    frame_ids = [v.frame_id for v in values]
    if header["source_info"]["frame_id_dtype"] == "text":
        if any(not isinstance(fid, str) for fid in frame_ids):
            raise InputError("frame IDs must be strings like those of the source")
        frame_id = np.array(frame_ids, dtype=object)
    else:
        if any(isinstance(fid, str) or fid is None for fid in frame_ids):
            raise InputError("frame IDs must be integers like those of the source")
        frame_id = _bounded("frame_id", np.array(frame_ids, dtype=np.int64), "<i4")
    tensors = np.array([v.tensor for v in values]).reshape(n, 3, 3)

    def frame(name):
        if coordinates == name:
            return tensors
        return np.array([v.tensor_in(name) for v in values]).reshape(n, 3, 3)

    def stack(name, shape):
        return np.array([getattr(v, name) for v in values], dtype=np.float64).reshape(
            (n,) + shape
        )

    kept = [v.kept for v in values]
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum([len(k) for k in kept], out=offsets[1:])
    results = {
        "frame_index": _bounded(
            "frame_index", _integers([s["frame_index"] for s in selections]), "<i4"
        ),
        "frame_id": frame_id,
        "pattern_index": _bounded(
            "pattern_index", np.array([v.pattern_index for v in values], dtype=np.int64), "<i2"
        ),
        "source_pattern_row": _integers([s["source_pattern_row"] for s in selections]),
        "sample_positions": np.array(
            [[_nan(x) for x in s["sample_position"]] for s in selections], dtype=np.float64
        ).reshape(n, 3),
        "depths": np.array([_nan(s["depth"]) for s in selections], dtype=np.float64),
        "status": np.array([layout.STATUS_CODES[v.status] for v in values], dtype=np.int8),
        "message": np.array([v.message for v in values], dtype=object),
        "tensor_beamline": frame("beamline"),
        "tensor_crystal": frame("crystal"),
        "principal_strains": principal_strains(tensors),
        "von_mises_strain": np.array([v.von_mises_strain for v in values], dtype=np.float64),
        "rotation": stack("rotation", (3, 3)),
        "initial_reciprocal": np.array(
            [
                np.full((3, 3), np.nan)
                if v.measurements.initial_reciprocal is None
                else v.measurements.initial_reciprocal
                for v in values
            ],
            dtype=np.float64,
        ).reshape(n, 3, 3),
        "reciprocal": stack("reciprocal", (3, 3)),
        "cell_parameters": stack("cell_parameters", (6,)),
        "working_cell_parameters": stack("working_cell_parameters", (6,)),
        "rms_error_deg": stack("rms_error_deg", ()),
        "rms_kept_error_deg": stack("rms_kept_error_deg", ()),
        "condition_number": stack("condition_number", ()),
        "n_parameters": _bounded(
            "n_parameters", np.array([v.n_parameters for v in values], dtype=np.int64), "<i2"
        ),
        "rank": _bounded("rank", np.array([v.rank for v in values], dtype=np.int64), "<i2"),
        "nfev": np.array([v.nfev for v in values], dtype=np.int64),
        "n_reflections_input": _bounded("n_reflections_input", np.diff(offsets), "<i4"),
        "n_reflections_kept": _bounded(
            "n_reflections_kept", np.array([k.sum() for k in kept], dtype=np.int64), "<i4"
        ),
        "trim_skipped": np.array([v.trim_skipped for v in values], dtype=np.uint8),
        "reflection_offsets": offsets,
    }
    if coordinates in ("sample", "xhf"):
        results["tensor_requested"] = tensors
    reflections = {
        "peak_index": _bounded(
            "peak_index",
            _stack([v.measurements.peak_indices for v in values], (), np.int64),
            "<i4",
        ),
        "hkl": _bounded(
            "hkl", _stack([v.measurements.hkl for v in values], (3,), np.int64), "<i2"
        ),
        "measured_qhat": _stack([v.measurements.qhat for v in values], (3,)),
        "predicted_qhat": _stack([v.predicted_qhat for v in values], (3,)),
        "measured_xy": _stack([v.measurements.xy for v in values], (2,)),
        "predicted_xy": _stack([v.predicted_xy for v in values], (2,)),
        "angular_residual_deg": _stack([v.angular_residual_deg for v in values], ()),
        "predicted_energy_kev": _stack([v.predicted_energy_kev for v in values], ()),
        "kept": _stack(kept, (), np.uint8),
    }
    if cutoff:
        reflections["initial_angular_residual_deg"] = _stack(
            [v.initial_angular_residual_deg for v in values], ()
        )
    _check_columns(
        results,
        reflections,
        n_parameters=3 + int(_mask(fit_mask)[0].sum()),
        cutoff=cutoff,
    )
    frame_ids = [_frame_id_value(x) for x in results["frame_id"]]
    for i, selection in enumerate(selections):
        _check_selection(
            selection,
            frame_ids[i],
            results["frame_index"][i],
            results["pattern_index"][i],
            results["source_pattern_row"][i],
            results["sample_positions"][i],
            results["depths"][i],
        )
    _check_frames(
        results["frame_index"], frame_ids, results["sample_positions"], results["depths"]
    )
    provenance, geometry_xml = _v2_provenance(
        measurements, fits, results, reflections, frame_ids
    )
    return results, reflections, provenance, geometry_xml


# Selection keys that identify a fit's parent rows; required in version 2.
_IDENTITY = (
    "frame_id",
    "frame_index",
    "source_pattern_row",
    "sample_position",
    "depth",
    "frame_pattern_rows",
)


def _integers(values):
    if any(isinstance(v, bool) or not isinstance(v, int) for v in values):
        raise InputError("parent frame and pattern rows must be integers")
    return np.array(values, dtype=np.int64)


def _v2_provenance(measurements, fits, results, reflections, frame_ids):
    """Return the provenance datasets: shared defaults and each row's changes.

    Keys that the row's columns contain are rebuilt from them on reading,
    keys shared by the fits of one frame are stored once per frame, and the
    starting-model arrays of each fit are float64 datasets.
    """
    offsets = results["reflection_offsets"]
    xy, peaks = reflections["measured_xy"], reflections["peak_index"]
    frame_index = results["frame_index"]
    selections = [m["selection"] for m in measurements]

    measurement_common = factor.choose_defaults(
        measurements, exclude={"selection", *factor.MEASUREMENT_DERIVED}
    )
    rows_of_frame = {}
    for i, fi in enumerate(frame_index.tolist()):
        rows_of_frame.setdefault(fi, []).append(i)
    frame_level = [
        {k: v for k, v in s.items() if k not in factor.SELECTION_DERIVED} for s in selections
    ]
    frame_defaults = {
        fi: factor.choose_defaults([frame_level[i] for i in rows])
        for fi, rows in rows_of_frame.items()
    }
    selection_common = factor.choose_defaults(list(frame_defaults.values()))
    frames = np.array(sorted(frame_defaults), dtype=np.int32)
    frame_rows = [
        json.dumps(factor.remainder(frame_defaults[fi], selection_common), sort_keys=True)
        for fi in frames.tolist()
    ]

    measurement_rows = []
    for i, measurement in enumerate(measurements):
        a, b = int(offsets[i]), int(offsets[i + 1])
        top = {k: v for k, v in measurement.items() if k != "selection"}
        row = factor.remainder(
            top,
            {
                **measurement_common,
                **factor.measurement_derived(xy[a:b], results["depths"][i]),
            },
        )
        selection = factor.remainder(
            selections[i],
            {
                **frame_defaults[int(frame_index[i])],
                **factor.selection_derived(
                    frame_ids[i],
                    frame_index[i],
                    results["source_pattern_row"][i],
                    results["sample_positions"][i],
                    results["depths"][i],
                    peaks[a:b],
                ),
            },
        )
        if selection:
            row["selection"] = selection
        measurement_rows.append(json.dumps(row, sort_keys=True))

    n = len(fits)
    typed = {
        name: np.full((n,) + shape, np.nan) for name, shape in factor.FIT_TYPED.items()
    }
    fit_common = factor.choose_defaults(
        fits, exclude={*factor.FIT_TYPED, *factor.FIT_DERIVED}
    )
    fit_rows = []
    for i, fit in enumerate(fits):
        derived = factor.fit_derived(results["initial_reciprocal"][i])
        for name, shape in factor.FIT_TYPED.items():
            value = factor.typed_value(fit[name], shape) if name in fit else None
            if value is not None:
                typed[name][i] = value
                derived[name] = fit[name]
        fit_rows.append(
            json.dumps(factor.remainder(fit, {**fit_common, **derived}), sort_keys=True)
        )

    geometry_xml = None
    if isinstance(measurement_common.get("geometry_xml"), str):
        geometry_xml = measurement_common.pop("geometry_xml")
    provenance = {
        "measurement_common_json": json.dumps(measurement_common, sort_keys=True),
        "selection_common_json": json.dumps(selection_common, sort_keys=True),
        "frame_index": frames,
        "frame_selection_json": np.array(frame_rows, dtype=object),
        "measurement_row_json": np.array(measurement_rows, dtype=object),
        "fit_common_json": json.dumps(fit_common, sort_keys=True),
        "fit_row_json": np.array(fit_rows, dtype=object),
        **typed,
    }
    return provenance, geometry_xml


def _create(group, name, data, dtype, attrs):
    dataset = group.create_dataset(name, data=data, dtype=dtype)
    for key, value in attrs.items():
        dataset.attrs[key] = np.array(value, dtype=UTF8) if isinstance(value, list) else value
    return dataset


def _write_v2(path, values, header, *, overwrite):
    """Check, write, reopen and publish a version-2 file at a checked destination."""
    results, reflections, provenance, geometry_xml = _v2_tables(values, header)
    settings = header["settings"]
    temporary = _temporary(path)
    try:
        with h5py.File(temporary, "w") as target:
            write_root_attributes(target, format_name=layout.FORMAT, version=2)
            for name, value in layout.ROOT_ATTRIBUTES.items():
                target.attrs[name] = value
            target.attrs["result_coordinates"] = settings["coordinates"]
            target.attrs["count"] = len(values)
            source = target.create_group("source")
            for name, value in header["source"].items():
                source.attrs[name] = value
            if geometry_xml is not None:
                _create(source, "geometry_xml", geometry_xml, UTF8, {
                    "description": "Geometry XML used by every fit",
                })
            _create(source, "reference_cell", settings["reference_parameters_nm_deg"], "<f8", {
                "component_units": list(layout.CELL_UNITS),
                "columns": list(layout.CELL),
                "description": "Effective unstrained reference cell",
            })
            _create(source, "reference_reciprocal", header["reference_reciprocal"], "<f8", {
                **layout.RECIPROCAL,
                "description": "Reciprocal lattice of the reference cell, native c-parallel-z basis",
            })
            fit = target.create_group("fit")
            fit.attrs["fit_mask"] = settings["fit_mask"]
            fit.attrs["max_nfev"] = settings["max_nfev"]
            fit.attrs["condition_limit"] = settings["condition_limit"]
            fit.attrs["max_residual_deg"] = _nan(settings["max_residual_deg"])
            fit.attrs["min_reflections"] = settings["min_reflections"] or 0
            fit.attrs["cutoff_policy"] = layout.CUTOFF_POLICY
            group = target.create_group("results")
            specs = dict(layout.RESULTS)
            if "tensor_requested" in results:
                dtype, shape, attrs = layout.TENSOR_REQUESTED
                attrs = {
                    **attrs,
                    "coordinates": settings["coordinates"],
                    "description": attrs["description"].replace(
                        "requested", settings["coordinates"]
                    ),
                }
                specs["tensor_requested"] = (dtype, shape, attrs)
            for name, (dtype, _, attrs) in specs.items():
                if name == "frame_id":
                    dtype = UTF8 if results[name].dtype == object else "<i4"
                _create(group, name, results[name], dtype, attrs)
            group = target.create_group("reflections")
            specs = dict(layout.REFLECTIONS)
            if "initial_angular_residual_deg" in reflections:
                specs["initial_angular_residual_deg"] = layout.INITIAL_RESIDUAL
            for name, (dtype, _, attrs) in specs.items():
                _create(group, name, reflections[name], dtype, attrs)
            group = target.create_group("provenance")
            for name, (dtype, _, attrs) in layout.PROVENANCE.items():
                _create(group, name, provenance[name], dtype, attrs)
        StrainDataset.open(temporary).close()
        publish_file(temporary, path, overwrite=overwrite)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _text(group, name):
    data = group[name]
    if data.shape != () or h5py.check_string_dtype(data.dtype) is None:
        raise InputError(f"{data.name} must be a scalar UTF-8 string")
    return data.asstr()[()]


def _array(group, name, shape, units, dtype="<f8"):
    data = group[name]
    if isinstance(units, tuple):
        valid_units = (
            data.attrs.get("units") is None
            and tuple(np.asarray(data.attrs.get("component_units", ())).astype(str))
            == units
        )
    else:
        valid_units = (
            data.attrs.get("units") == units and "component_units" not in data.attrs
        )
    if data.dtype != np.dtype(dtype) or data.shape != shape or not valid_units:
        raise InputError(f"{data.name} has invalid dtype, shape or units")
    return data[...]


def _scalar(group, name, dtype):
    data = group[name]
    if data.shape != () or data.dtype != np.dtype(dtype):
        raise InputError(f"{data.name} has invalid scalar dtype/shape")
    return data[()].item()


def _status(group):
    data = group["status"]
    if (
        data.shape != ()
        or data.dtype != layout.STATUS_TYPE
        or h5py.check_enum_dtype(data.dtype) != layout.STATUS_CODES
    ):
        raise InputError(f"{data.name} must use the strain-status enum")
    value = int(data[()])
    if value not in layout.STATUS_CODES.values():
        raise InputError(f"{data.name} has an unknown status code")
    return layout.STATUSES[value]


def load_strain_results(path):
    """Load and validate an ordered list of self-contained strain results.

    Parameters
    ----------
    path : str or pathlib.Path
        Standalone strain-results HDF5 file, format version 1 or 2.

    Returns
    -------
    list of StrainResult
        Results in saved order, including failed fits. Arrays are owned and
        read-only exactly as with freshly computed results.

    Notes
    -----
    No experimental inputs or original geometry paths are reopened. Reject
    unsupported versions, inconsistent shapes/units/types and result tensors
    inconsistent with their saved lattice/reference/frame with InputError.
    Version-2 files are checked as ``StrainDataset.validate_strict`` checks
    them. File I/O errors propagate. For maps of a large version-2 file,
    StrainDataset reads columns without building each result.
    """
    results = []
    try:
        with h5py.File(path, "r") as source:
            version = check_format_version(
                source, format_name=layout.FORMAT, supported_versions=layout.SUPPORTED_VERSIONS
            )
        if version == 2:
            with StrainDataset.open(path) as dataset:
                return dataset._results_list()
        with h5py.File(path, "r") as source:
            if (
                source.attrs.get("strain_measure") != "deviatoric Biot stretch"
                or source.attrs.get("scale_convention") != "reference volume"
                or source.attrs.get("shear_convention") != "tensor"
            ):
                raise InputError("unsupported strain convention metadata")
            count = source.attrs["count"]
            if (
                isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer))
                or count < 0
            ):
                raise InputError("result count must be a nonnegative integer")
            if set(source["results"]) != {str(i) for i in range(count)}:
                raise InputError("result count disagrees with stored groups")
            for i in range(count):
                group = source[f"results/{i}"]
                measured = group["measurements"]
                n = len(measured["hkl"])
                initial = _array(measured, "initial_reciprocal", (3, 3), "1/nm")
                has_initial = measured.attrs["has_initial"]
                if not isinstance(has_initial, (bool, np.bool_)):
                    raise InputError("has_initial must be boolean")
                if not has_initial:
                    if not np.isnan(initial).all():
                        raise InputError(
                            "unavailable initial lattice must contain NaNs"
                        )
                    initial = None
                data = StrainReflections(
                    _array(measured, "qhat", (n, 3), None),
                    _array(measured, "hkl", (n, 3), None, "<i8"),
                    initial,
                    _array(measured, "xy", (n, 2), "pixel"),
                    _array(measured, "peak_indices", (n,), None, "<i8"),
                    json.loads(_text(measured, "frame_id_json")),
                    _scalar(measured, "pattern_index", "<i8"),
                    _text(measured, "provenance_json"),
                )
                values = {name: _text(group, name) for name in layout.TEXT}
                values["status"] = _status(group)
                values.update(
                    {
                        name: _scalar(
                            group, name, "<f8" if name == "condition_number" else "<i8"
                        )
                        for name in layout.DIAGNOSTICS
                    }
                )
                for name, (shape, units) in layout.ARRAYS.items():
                    shape = tuple(n if s is None else s for s in shape)
                    values[name] = _array(group, name, shape, units)
                results.append(StrainResult(measurements=data, **values))
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid strain results file {path}: {error}") from error
    return results


def export_strain_csv(results, catalogue_path, reflections_path, *, overwrite=False):
    """Export separate fit-summary and reflection CSV tables.

    Parameters
    ----------
    results : StrainResult or list of StrainResult
        A result or ordered iterable, including failed fits.
    catalogue_path, reflections_path : str or pathlib.Path
        Distinct destinations, one row per fit and one row per reflection,
        respectively. Parent directories must exist.
    overwrite : bool
        Replace existing destinations only when True, default False.

    Returns
    -------
    tuple of pathlib.Path
        Published catalogue and reflection paths, in that order.

    Notes
    -----
    Column names state units. Each row records the fit frame, Biot measure,
    reference-volume normalization and tensor shear. ``n_reflections`` and
    ``n_reflections_input`` both count the input reflections; ``kept`` is 1
    for a reflection in the reported fit, and ``trim_skipped`` is 1 when the
    cutoff guardrail kept every reflection. Source frame IDs use JSON
    to preserve string versus integer identity. NaN means unavailable. Files
    are published independently after both are written; this is not a two-file
    transaction. HDF5 is the complete provenance-preserving artifact.
    """
    values = _results(results)
    paths = [
        _destination(p, values, overwrite) for p in (catalogue_path, reflections_path)
    ]
    if paths[0].resolve() == paths[1].resolve():
        raise InputError("catalogue and reflection CSV destinations must differ")
    temps = []
    try:
        for path in paths:
            temps.append(_temporary(path))
        common = [
            "result_index",
            "frame_id_json",
            "pattern_index",
            "status",
            "coordinates",
            "strain_measure",
            "scale_convention",
            "shear_convention",
        ]
        tensor_names = [f"epsilon_{i}{j}" for i in range(3) for j in range(3)]
        rotation_names = [f"rotation_{i}{j}" for i in range(3) for j in range(3)]
        reciprocal_names = [
            f"reciprocal_{i}{j}_nm_inv" for i in range(3) for j in range(3)
        ]
        with temps[0].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                common
                + [
                    "message",
                    "fit_mask",
                    "n_reflections",
                    "n_parameters",
                    "nfev",
                    "rms_error_deg",
                    "rank",
                    "condition_number",
                    "von_mises_strain_igor",
                    "principal_strain_min",
                    "principal_strain_mid",
                    "principal_strain_max",
                    "max_shear_strain",
                    "rms_kept_error_deg",
                    "n_reflections_input",
                    "n_reflections_kept",
                    "trim_skipped",
                ]
                + tensor_names
                + rotation_names
                + reciprocal_names
            )
            for i, value in enumerate(values):
                row = [
                    i,
                    json.dumps(value.frame_id),
                    value.pattern_index,
                    value.status,
                    value.coordinates,
                    "Biot deviatoric",
                    "reference volume",
                    "tensor",
                ]
                writer.writerow(
                    row
                    + [
                        value.message,
                        value.fit_mask,
                        len(value.measurements.hkl),
                        value.n_parameters,
                        value.nfev,
                        value.rms_error_deg,
                        value.rank,
                        value.condition_number,
                        value.von_mises_strain,
                        *value.principal_strains,
                        value.max_shear_strain,
                        value.rms_kept_error_deg,
                        value.n_reflections_input,
                        value.n_reflections_kept,
                        int(value.trim_skipped),
                    ]
                    + value.tensor.ravel().tolist()
                    + value.rotation.ravel().tolist()
                    + value.reciprocal.ravel().tolist()
                )
        columns = [
            "peak_index",
            "h",
            "k",
            "l",
            "measured_x_px",
            "measured_y_px",
            "predicted_x_px",
            "predicted_y_px",
            "angular_residual_deg",
            "predicted_energy_kev",
            "kept",
            "initial_angular_residual_deg",
        ]
        with temps[1].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(common + columns)
            for i, value in enumerate(values):
                identity = [
                    i,
                    json.dumps(value.frame_id),
                    value.pattern_index,
                    value.status,
                    value.coordinates,
                    "Biot deviatoric",
                    "reference volume",
                    "tensor",
                ]
                data = value.measurements
                energies = value.predicted_energy_kev
                initial = value.initial_angular_residual_deg
                if initial is None:
                    initial = np.full(len(data.hkl), np.nan)
                for j in range(len(data.hkl)):
                    writer.writerow(
                        identity
                        + [
                            data.peak_indices[j],
                            *data.hkl[j],
                            *data.xy[j],
                            *value.predicted_xy[j],
                            value.angular_residual_deg[j],
                            energies[j],
                            int(value.kept[j]),
                            initial[j],
                        ]
                    )
        for temporary, path in zip(temps, paths):
            publish_file(temporary, path, overwrite=overwrite)
    finally:
        for temporary in temps:
            temporary.unlink(missing_ok=True)
    return tuple(paths)
