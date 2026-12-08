# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Validated, explicitly published energy-scan Q profiles."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np

from lauelab._hdf5 import UTF8, check_format_version, set_units, write_root_attributes
from lauelab.indexing.errors import InputError

from . import _scan_layout as layout
from ._core import _count, _normalization, _number, _units_label, _validate_values
from ._io import _dataset, _publish, _reject_constant, _text, _validate_selection_geometry
from ._scan import AXES, DEFAULT_MAX_SCAN_BINS, QScan, _check_frames, _check_provenance_values

_ROWS = 65_536


def _units(units, provenance):
    mode = provenance["normalization"]["mode"]
    if units == "by_intensity":
        return _units_label(mode, provenance["normalization"].get("intensity_units"))
    if units == "by_normalization":
        return {"none": None, "exposure": "1/s", "i0": "unspecified"}[mode]
    return units


def _settings(provenance, provenance_json):
    p = provenance
    try:
        selection, geometry = p["selection"], p["geometry"]
        cal = geometry["calibration"]
        return {
            "parameters/start": selection["start"], "parameters/group": selection["group"],
            "parameters/roi": selection["roi"], "parameters/hc_kev_nm": p["hc_kev_nm"],
            "parameters/normalization": p["normalization"]["mode"],
            "parameters/position_tolerance_um": p["positions"]["tolerance_um"],
            "geometry/pixels": [cal["nx"], cal["ny"]],
            "geometry/size_um": [cal["size_x"], cal["size_y"]],
            "geometry/translation_um": cal["translation"],
            "geometry/rotation_vector_rad": cal["rotation_vector"], "geometry/rotation": cal["rotation"],
            "geometry/detector_id": cal["detector_id"], "geometry/detector_index": geometry["detector_index"],
            "geometry/xml": geometry["xml"] or "", "provenance/json": provenance_json,
        }
    except (KeyError, TypeError) as error:
        raise InputError("saving requires complete provenance from q_scan") from error


def _frame_quantities(provenance, n_frames):
    """Per-frame normalization quantities from the provenance, NaN where unused."""
    frames = provenance["frames"]
    if not isinstance(frames, list) or len(frames) != n_frames:
        raise InputError("provenance must describe every frame")
    return {path: np.array([float(frame["normalization"].get(name, np.nan)) for frame in frames])
            for path, (name, _) in layout.FRAME_NORMALIZATION.items()}


def _check_provenance(provenance, n_frames):
    """Check settings that need no array: selection, geometry, normalization of each frame."""
    try:
        mode = provenance["normalization"]["mode"]
        if mode not in ("none", "exposure", "i0"):
            raise ValueError("invalid normalization mode")
        selection = provenance["selection"]
        _validate_selection_geometry({"source": {"shape": selection["shape"]}, "selection": selection,
                                      "geometry": provenance["geometry"],
                                      "diagnostics": provenance["diagnostics"]})
        _number(provenance["hc_kev_nm"], "hc_kev_nm", positive=True)
        _number(provenance["positions"]["tolerance_um"], "position_tolerance_um", positive=True)
        if not set(provenance["positions"]["group_by"]) <= set(AXES):
            raise ValueError("invalid group_by")
        frames = provenance["frames"]
        if not isinstance(frames, list) or len(frames) != n_frames:
            raise ValueError("provenance must describe every frame")
        factors = []
        for frame in frames:
            recorded = frame["normalization"]
            quantities = {name: recorded[name] for name, _ in layout.FRAME_NORMALIZATION.values() if name in recorded}
            if mode == "i0" and recorded.get("i0_gain_assumed"):
                quantities.pop("i0_gain")
            if _normalization(mode, quantities) != recorded:
                raise ValueError("a frame's normalization disagrees with its recorded quantities")
            factors.append(recorded["factor"])
        return np.array(factors, dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid scientific provenance: {error}") from error


def _shape(symbolic, n, p, f):
    return tuple({"q": n, "p": p, "f": f}.get(axis, axis) for axis in symbolic)


def _validate(source, max_bins):
    try:
        check_format_version(source, format_name=layout.FORMAT, supported_versions=(layout.VERSION,))
    except ValueError as error:
        raise InputError(str(error)) from error
    for name in ("created", "lauelab_version"):
        if not isinstance(source.attrs.get(name), (str, bytes)) or not source.attrs[name]:
            raise InputError(f"missing or invalid root attribute {name}")
    for path in ("q_nm_inv", "profiles/intensity_mean", "frames/position_index"):
        if path not in source or not isinstance(source[path], h5py.Dataset):
            raise InputError(f"missing required dataset /{path}")
    n = source["q_nm_inv"].shape[0] if source["q_nm_inv"].ndim == 1 else 0
    rows = source["profiles/intensity_mean"]
    p = rows.shape[0] if rows.ndim == 2 else 0
    f = source["frames/position_index"].shape[0] if source["frames/position_index"].ndim == 1 else 0
    if n < 2 or p < 1 or f < 1:
        raise InputError("a Q scan needs >= 2 Q centers, >= 1 position and >= 1 frame")
    if p*n > max_bins:
        raise InputError(f"{p} positions × {n} Q centers exceed max_bins={max_bins}")
    try:
        provenance_json = _text(_dataset(source, "provenance/json", "text", (), None))
        provenance = json.loads(provenance_json, parse_constant=_reject_constant)
        if not isinstance(provenance, dict):
            raise ValueError("provenance must be a JSON object")
        factors = _check_provenance(provenance, f)
        expected = _settings(provenance, provenance_json)
        quantities = _frame_quantities(provenance, f)
        arrays = {path: _dataset(source, path, dtype, _shape(shape, n, p, f), _units(units, provenance))
                  for path, (_, dtype, shape, units) in layout.ARRAYS.items()}
        for path, (_, units) in layout.FRAME_NORMALIZATION.items():
            data = _dataset(source, path, "float64", (f,), units)
            if not np.array_equal(data[...], quantities[path], equal_nan=True):
                raise ValueError(f"/{path} disagrees with the recorded frame normalization")
        for path, (dtype, shape, units) in layout.SETTINGS.items():
            _dataset(source, path, dtype, shape, units)
            actual = _text(source[path]) if dtype == "text" else source[path][()]
            value = expected[path]
            if not (actual == value if dtype == "text" else np.array_equal(actual, np.asarray(value), equal_nan=True)):
                raise ValueError(f"/{path} disagrees with scientific provenance")
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid scientific provenance: {error}") from error
    if not np.array_equal(arrays["frames/normalization_factor"][...], factors):
        raise InputError("/frames/normalization_factor disagrees with the recorded frame normalization")

    q = arrays["q_nm_inv"][...]
    first, last = float(q[0]), float(q[-1])
    if not np.isfinite([first, last]).all() or first < 0 or first >= last:
        raise InputError("Q endpoints must be finite and 0 <= first < last")
    step = (last-first)/(n-1)
    if not np.allclose(q, first+np.arange(n)*step, rtol=8*np.finfo(float).eps,
                       atol=8*np.finfo(float).eps*max(1.0, last)) or (np.diff(q) <= 0).any():
        raise InputError("Q centers must be uniformly spaced and increasing")
    row_totals, nonfinite = np.zeros(p, dtype=np.int64), 0
    chunk = max(1, _ROWS//n)
    names = ("profiles/intensity_mean", "profiles/intensity_sum", "profiles/pixel_count", "profiles/nonfinite_pixel_count")
    for row in range(0, p, chunk):
        values = [arrays[name][row:row+chunk] for name in names]
        _validate_values(q, *values)
        row_totals[row:row+chunk] = values[2].sum(axis=1)
        nonfinite += int(values[3].sum())
    frame_values = {layout.ARRAYS[path][0]: arrays[path][...] for path in layout.ARRAYS if not path.startswith("profiles/")}
    frame_values["pixel_count"] = row_totals[:, None]  # row totals: compared with the frame pixel counts
    _check_frames(frame_values, p)
    _check_provenance_values(frame_values, provenance)
    total = int(row_totals.sum())
    try:
        grid, diagnostics = provenance["grid"], provenance["diagnostics"]
        if (grid["points"] != n or grid["first_nm_inv"] != first or grid["last_nm_inv"] != last
                or grid["step_nm_inv"] != step or diagnostics["frame_count"] != f
                or diagnostics["assigned_pixel_count"] != total or diagnostics["nonfinite_pixel_count"] != nonfinite
                or not total):
            raise ValueError("profile totals/grid disagree with provenance")
    except (KeyError, TypeError, ValueError) as error:
        raise InputError(f"invalid scan diagnostics: {error}") from error
    return provenance


def validate_q_scan_file(path, *, max_bins=DEFAULT_MAX_SCAN_BINS) -> None:
    """Validate format, units, settings and arrays of a saved Q scan with bounded reads.

    The allocation guard ``n_positions × n_q <= max_bins`` is checked before
    reading profile arrays, which are then read in blocks of rows. Validation
    failures raise InputError; opening failures raise OSError. No source
    frame is opened.
    """
    limit = _count(max_bins, "max_bins")
    with h5py.File(path, "r") as source:
        _validate(source, limit)


def save_q_scan(result: QScan, path, *, overwrite=False) -> Path:
    """Save a standalone versioned HDF5 Q scan with its per-frame values and provenance.

    Source, dark and mask pixels are not stored. A closed, validated
    temporary file is published in the destination directory. An existing
    file requires overwrite=True.
    """
    if not isinstance(result, QScan):
        raise TypeError("result must be a QScan")
    provenance = result.provenance
    n_frames = len(result.frame_position_index)
    settings = _settings(provenance, result._provenance_json)
    _check_provenance(provenance, n_frames)
    quantities = _frame_quantities(provenance, n_frames)

    def write(partial):
        with h5py.File(partial, "w") as target:
            write_root_attributes(target, format_name=layout.FORMAT, version=layout.VERSION)
            for path, (name, dtype, _, units) in layout.ARRAYS.items():
                set_units(target.create_dataset(path, data=getattr(result, name), dtype=dtype), _units(units, provenance))
            for path, (_, units) in layout.FRAME_NORMALIZATION.items():
                set_units(target.create_dataset(path, data=quantities[path], dtype="float64"), units)
            for path, (dtype, shape, units) in layout.SETTINGS.items():
                set_units(target.create_dataset(path, data=settings[path], dtype=UTF8 if dtype == "text" else dtype), units)

    size = result.intensity_mean.size
    return _publish(path, overwrite, write,
                    lambda partial: validate_q_scan_file(partial, max_bins=max(DEFAULT_MAX_SCAN_BINS, size)))


def load_q_scan(path, *, max_bins=DEFAULT_MAX_SCAN_BINS) -> QScan:
    """Load a validated Q scan with owned, read-only arrays.

    No source frame or geometry file is opened. ``n_positions × n_q`` is
    checked against max_bins before arrays are read.
    """
    limit = _count(max_bins, "max_bins")
    with h5py.File(path, "r") as source:
        provenance = _validate(source, limit)
        values = {name: source[path][...] for path, (name, *_) in layout.ARRAYS.items()}
    return QScan(**values, provenance=provenance)
