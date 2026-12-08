# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Energy-scan reduction to Q profiles per sample position, derived from EnergyScansN.ipf."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.metadata import version
import json
from numbers import Integral, Real
from os import PathLike
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from lauelab._frame import _point_metadata, read_h5_header, roi_to_detector_pixels
from lauelab.indexing import FrameMetadata, InputError, ScanFrame

from ._core import (
    _BLOCK_PIXELS, HC_KEV_NM, _accumulate, _assign, _beam, _bounds, _count, _declaration,
    _detector, _geometry, _identity, _json_text, _load_dark, _match_dark, _metadata,
    _normalization, _number, _pair, _q_from_factor, _ray_factor, _round_igor, _units_label,
    _validate_values,
)

DEFAULT_MAX_SCAN_BINS = 20_000_000
Q_STEP_FACTOR = 1.1                 # Igor DEFAULT_dQfactor
ENERGY_STEP_THRESHOLD_KEV = 0.0002  # Igor FindStepSizeInVec threshold in Fill_Q_Positions (0.2 eV)
AXES = ("x", "y", "z", "depth")
_FLOAT_FIELDS = ("intensity_mean", "intensity_sum")
_COUNT_FIELDS = ("pixel_count", "nonfinite_pixel_count")
_NORMALIZATION_QUANTITIES = ("exposure_seconds", "i0_counts", "scaler_count_time_seconds", "i0_gain")


def _readonly(values, dtype, shape, name):
    source = np.asarray(values)
    if source.dtype.kind not in "iuf":
        raise InputError(f"{name} must be a real numeric array")
    if np.dtype(dtype).kind == "i" and (source.dtype.kind not in "iu" or (source > np.iinfo(np.int64).max).any()):
        raise InputError(f"{name} must contain int64-representable integers")
    with np.errstate(over="raise", invalid="ignore"):
        try:
            array = np.array(source, dtype=dtype, copy=True)
        except FloatingPointError as error:
            raise InputError(f"{name} overflows float64") from error
    if array.shape != shape:
        raise InputError(f"{name} must have shape {shape}, got {array.shape}")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, init=False)
class QScan:
    """Q profiles of an energy scan, one per sample position, with per-frame values.

    Parameters
    ----------
    q_nm_inv : numpy.ndarray
        Uniform, increasing Q centers in 1/nm including 2π, shape ``(n_q,)``.
    intensity_mean, intensity_sum : numpy.ndarray
        Float64 mean and sum of normalized dark-corrected intensity, shape
        ``(n_positions, n_q)``. Empty means and contaminated means/sums are NaN.
    pixel_count, nonfinite_pixel_count : numpy.ndarray
        Int64 pixel samples (one per included pixel per frame) and nonfinite
        samples per bin, shape ``(n_positions, n_q)``.
    sample_position_um : numpy.ndarray
        Recorded sample ``(x, y, z)`` of each position in µm, in acquisition
        coordinates, shape ``(n_positions, 3)``. NaN where a member frame lacks
        the coordinate or the member frames differ by more than the tolerance.
    depth_um : numpy.ndarray
        Recorded or explicit depth of each position in µm, shape
        ``(n_positions,)``, NaN under the same rule.
    frame_count : numpy.ndarray
        Int64 number of frames of each position, shape ``(n_positions,)``.
    frame_position_index : numpy.ndarray
        Int64 position index of each input frame, shape ``(n_frames,)``.
    frame_energy_kev, frame_depth_um, frame_normalization_factor : numpy.ndarray
        Photon energy, depth used for Q (µm) and intensity factor of each
        frame, shape ``(n_frames,)``.
    frame_sample_position_um : numpy.ndarray
        Recorded sample ``(x, y, z)`` of each frame in µm, NaN when absent,
        shape ``(n_frames, 3)``.
    frame_pixel_count : numpy.ndarray
        Int64 number of pixels of each frame assigned to the grid, shape
        ``(n_frames,)``.
    provenance : typing.Mapping
        Settings, geometry, grid, diagnostics and per-frame source identities.

    Notes
    -----
    Arrays are copied and marked read-only. Counts are diagnostics, not
    statistical uncertainties. :func:`q_scan` creates this result and
    :func:`load_q_scan` reads it from a file.
    """

    q_nm_inv: np.ndarray
    intensity_mean: np.ndarray
    intensity_sum: np.ndarray
    pixel_count: np.ndarray
    nonfinite_pixel_count: np.ndarray
    sample_position_um: np.ndarray
    depth_um: np.ndarray
    frame_count: np.ndarray
    frame_position_index: np.ndarray
    frame_energy_kev: np.ndarray
    frame_depth_um: np.ndarray
    frame_sample_position_um: np.ndarray
    frame_normalization_factor: np.ndarray
    frame_pixel_count: np.ndarray
    _provenance_json: str = field(repr=False)

    def __init__(self, q_nm_inv, intensity_mean, intensity_sum, pixel_count, nonfinite_pixel_count,
                 sample_position_um, depth_um, frame_count, frame_position_index, frame_energy_kev,
                 frame_depth_um, frame_sample_position_um, frame_normalization_factor,
                 frame_pixel_count, provenance):
        q = np.asarray(q_nm_inv)
        if q.ndim != 1 or len(q) < 2:
            raise InputError("q_nm_inv must be one-dimensional with at least two centers")
        rows = np.asarray(intensity_mean)
        if rows.ndim != 2 or rows.shape[0] < 1:
            raise InputError("intensity_mean must have shape (n_positions, n_q) with n_positions >= 1")
        n_positions, n = rows.shape[0], len(q)
        n_frames = np.asarray(frame_position_index).shape[0] if np.ndim(frame_position_index) == 1 else -1
        if n_frames < 1:
            raise InputError("frame_position_index must be one-dimensional with at least one frame")
        values = {
            "q_nm_inv": _readonly(q, np.float64, (n,), "q_nm_inv"),
            "intensity_mean": _readonly(intensity_mean, np.float64, (n_positions, n), "intensity_mean"),
            "intensity_sum": _readonly(intensity_sum, np.float64, (n_positions, n), "intensity_sum"),
            "pixel_count": _readonly(pixel_count, np.int64, (n_positions, n), "pixel_count"),
            "nonfinite_pixel_count": _readonly(nonfinite_pixel_count, np.int64, (n_positions, n), "nonfinite_pixel_count"),
            "sample_position_um": _readonly(sample_position_um, np.float64, (n_positions, 3), "sample_position_um"),
            "depth_um": _readonly(depth_um, np.float64, (n_positions,), "depth_um"),
            "frame_count": _readonly(frame_count, np.int64, (n_positions,), "frame_count"),
            "frame_position_index": _readonly(frame_position_index, np.int64, (n_frames,), "frame_position_index"),
            "frame_energy_kev": _readonly(frame_energy_kev, np.float64, (n_frames,), "frame_energy_kev"),
            "frame_depth_um": _readonly(frame_depth_um, np.float64, (n_frames,), "frame_depth_um"),
            "frame_sample_position_um": _readonly(frame_sample_position_um, np.float64, (n_frames, 3), "frame_sample_position_um"),
            "frame_normalization_factor": _readonly(frame_normalization_factor, np.float64, (n_frames,), "frame_normalization_factor"),
            "frame_pixel_count": _readonly(frame_pixel_count, np.int64, (n_frames,), "frame_pixel_count"),
        }
        _validate_values(*(values[name] for name in ("q_nm_inv", *_FLOAT_FIELDS, *_COUNT_FIELDS)))
        q = values["q_nm_inv"]
        if not np.allclose(q, np.linspace(q[0], q[-1], n), rtol=8*np.finfo(float).eps,
                           atol=8*np.finfo(float).eps*max(1.0, q[-1])):
            raise InputError("Q centers must be uniformly spaced")
        _check_frames(values, n_positions)
        if not isinstance(provenance, Mapping):
            raise InputError("provenance must be a mapping")
        for name, array in values.items():
            object.__setattr__(self, name, array)
        object.__setattr__(self, "_provenance_json", _json_text(provenance))

    @property
    def provenance(self) -> dict:
        """Return a fresh copy of settings, geometry, diagnostics and frame identities."""
        return json.loads(self._provenance_json)

    @property
    def intensity_label(self) -> str:
        """Intensity-axis label identifying the scalar correction mode."""
        mode = self.provenance["normalization"]["mode"]
        return {"none": "Intensity", "exposure": "Intensity / s", "i0": "Intensity / I₀"}[mode]

    @property
    def intensity_units(self) -> str:
        """Known raw/exposure units, or 'unspecified' for I0-relative intensity."""
        p = self.provenance
        return _units_label(p["normalization"]["mode"], p["normalization"].get("intensity_units"))


def _check_frames(values, n_positions):
    index = values["frame_position_index"]
    if (index < 0).any() or (index >= n_positions).any():
        raise InputError("frame_position_index must refer to an existing position")
    if not np.array_equal(np.bincount(index, minlength=n_positions), values["frame_count"]):
        raise InputError("frame_count must equal the number of frames assigned to each position")
    if (values["frame_pixel_count"] < 0).any():
        raise InputError("frame_pixel_count must be nonnegative")
    totals = np.zeros(n_positions, dtype=np.int64)
    np.add.at(totals, index, values["frame_pixel_count"])
    if not np.array_equal(values["pixel_count"].sum(axis=1), totals):
        raise InputError("each position's profile occupancy must equal the sum of its frames' pixel counts")
    energy, factor = values["frame_energy_kev"], values["frame_normalization_factor"]
    if not (np.isfinite(energy) & (energy > 0)).all() or not (np.isfinite(factor) & (factor > 0)).all():
        raise InputError("frame energies and normalization factors must be finite and positive")
    if not np.isfinite(values["frame_depth_um"]).all():
        raise InputError("frame depths must be finite")


# --- input expansion and per-frame headers -------------------------------------------------


def _expand(frames):
    from lauelab.reconstruct import ScanReader

    if isinstance(frames, ScanReader):
        expanded = []
        for entry in frames.points:
            if not entry.complete:
                raise InputError(f"point {entry.point_id!r} is {entry.status}; pass a list of ScanFrame "
                                 f"references to reduce part of a scan")
            path = frames.point_path(entry.point_id)
            expanded += [ScanFrame(path, entry.point_id, depth) for depth in range(entry.shape[0])]
        if not expanded:
            raise InputError("the scan has no frames")
        return expanded
    if isinstance(frames, (str, bytes, PathLike, np.ndarray, ScanFrame)) or not isinstance(frames, Sequence):
        raise InputError("frames must be a ScanReader or a sequence of frames")
    if not frames:
        raise InputError("frames must contain at least one frame")
    return list(frames)


def _label(index, frame):
    if isinstance(frame, ScanFrame):
        return f"frame {index} ({Path(frame.path).name}, point {frame.point_id!r}, depth index {frame.depth_index})"
    if isinstance(frame, (str, PathLike)):
        return f"frame {index} ({Path(frame).name})"
    return f"frame {index} (array)"


def _headers(frames):
    """Yield (shape, dtype, file_metadata, processing, identity) without reading pixels."""
    from lauelab.reconstruct import PointReader

    point, point_path = None, None
    try:
        for index, frame in enumerate(frames):
            try:
                if isinstance(frame, ScanFrame):
                    if point is None or point_path != frame.path:
                        if point is not None:
                            point.close()
                        point, point_path = PointReader(frame.path), frame.path
                    metadata, processing = _point_metadata(point, frame, True)
                    processing["sample_components"] = tuple(float(v) for v in point.sample_position)
                    shape, dtype = tuple(point.shape[1:]), np.dtype(point.dtype)
                    identity = {"kind": "scan_frame", "path": str(Path(frame.path).resolve()),
                                "point_id": frame.point_id, "depth_index": frame.depth_index}
                elif isinstance(frame, (str, PathLike)):
                    shape, dtype, metadata, processing = read_h5_header(frame, energy_metadata=True)
                    identity = {"kind": "hdf5", "path": str(Path(frame).resolve())}
                else:
                    image = np.asarray(frame)
                    shape, dtype, metadata, processing = image.shape, image.dtype, {}, {}
                    identity = {"kind": "array"}
            except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
                raise InputError(f"cannot read {_label(index, frame)}: {error}") from error
            if len(shape) != 2 or dtype.kind not in "iuf" or not all(shape):
                raise InputError(f"{_label(index, frame)} must be a nonempty 2D real integer/floating image; "
                                 f"got {shape}, {dtype}")
            yield tuple(int(v) for v in shape), np.dtype(dtype), metadata, processing, identity
    finally:
        if point is not None:
            point.close()


def _pixels(frame):
    from lauelab.reconstruct import PointReader

    if isinstance(frame, ScanFrame):
        with PointReader(frame.path) as point:
            return point.frame(frame.depth_index)
    if isinstance(frame, (str, PathLike)):
        import h5py

        with h5py.File(frame, "r") as source:
            return source["entry1/data/data"][...]
    return np.asarray(frame)


def _per_frame(value, n, name):
    """Return one item per frame from None, a common value, or an exact-length sequence."""
    if value is None or isinstance(value, (Mapping, FrameMetadata, Real, np.generic)) or (
            isinstance(value, np.ndarray) and value.ndim == 0):
        return [value]*n
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise InputError(f"{name} must be a single value or a sequence with one item per frame")
    if len(value) != n:
        raise InputError(f"{name} has {len(value)} items for {n} frames")
    return list(value)


def _components(value, name):
    try:
        values = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as error:
        raise InputError(f"{name} must contain three real coordinates") from error
    if values.shape != (3,):
        raise InputError(f"{name} must contain three real coordinates")
    return tuple(float(v) for v in values)


def _sample(supplied, processing, file_metadata):
    """Sample (x, y, z) in µm: supplied, else the stored components, else the file's position; NaN if none."""
    if "sample_position" in supplied:
        return _components(supplied["sample_position"], "sample_position")
    if "sample_components" in processing:
        return tuple(np.nan if v is None else float(v) for v in processing["sample_components"])
    if file_metadata.get("sample_position") is not None:
        return _components(file_metadata["sample_position"], "sample_position")
    return (np.nan,)*3


def _decode(value):
    """Undo the JSON encoding of nonfinite floats in recorded metadata."""
    if isinstance(value, dict):
        if set(value) == {"nonfinite"}:
            return float(value["nonfinite"])
        return {key: _decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode(item) for item in value]
    return value


def _check_provenance_values(values, provenance):
    """Check per-frame and per-position values against those derived again from the frame records.

    The energy, depth and sample position of each frame, the grouping into
    positions and the position coordinates are recalculated from the recorded
    file metadata, supplied metadata and settings, as q_scan calculates them.
    """
    try:
        records, positions = provenance["frames"], provenance["positions"]
        point_metadata = provenance["point_metadata"]
        explicit = provenance["selection"]["depth"] == "explicit"
        n = len(records)
        energies, depths = np.empty(n), np.empty(n)
        coordinates = np.full((n, len(AXES)), np.nan)
        for index, record in enumerate(records):
            supplied = _decode(record["supplied_metadata"])
            file_metadata = _decode(record["file_metadata"] if "file_metadata" in record
                                    else point_metadata[record["source"]["path"]])
            processing = record["file_processing"]
            energies[index] = _number({**file_metadata, **supplied}.get("energy_kev"), "energy_kev", positive=True)
            stored = processing.get("depth")
            depth = _number(record["depth_um"], "depth_um")
            if not explicit and depth != (0.0 if stored is None else stored):
                raise InputError(f"frame {index}: depth_um disagrees with its stored depth")
            depths[index] = depth
            coordinates[index] = (*_sample(supplied, processing, file_metadata),
                                  depth if explicit or stored is not None else np.nan)
        group_by, tolerance, labels = tuple(positions["group_by"]), positions["tolerance_um"], positions["labels"]
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise InputError(f"invalid frame provenance: {error}") from error
    for name, expected in (("frame_energy_kev", energies), ("frame_depth_um", depths),
                           ("frame_sample_position_um", coordinates[:, :3])):
        if not np.array_equal(values[name], expected, equal_nan=True):
            raise InputError(f"{name} disagrees with the frame provenance")
    position = (np.zeros(n, dtype=np.int64) if not group_by and labels is None
                else _positions(coordinates, group_by, tolerance, labels))
    if not np.array_equal(values["frame_position_index"], position):
        raise InputError("frame_position_index disagrees with the grouping recalculated from the frame provenance")
    centers = _position_coordinates(coordinates, position, int(position.max())+1, tolerance)
    if not (np.array_equal(values["sample_position_um"], centers[:, :3], equal_nan=True)
            and np.array_equal(values["depth_um"], centers[:, 3], equal_nan=True)):
        raise InputError("position coordinates disagree with those recalculated from the frame provenance")


# --- positions -----------------------------------------------------------------------------


def _clusters(values, tolerance, axis):
    """Split sorted values at gaps larger than tolerance; return a cluster id per value."""
    missing = np.isnan(values)
    if missing.all():
        return np.zeros(len(values), dtype=np.int64)
    if missing.any():
        frames = ", ".join(map(str, np.flatnonzero(missing)[:5]))
        raise InputError(f"{axis} is recorded for some frames but not frames {frames}; "
                         f"use group_by or position_labels")
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    breaks = np.diff(ordered) > tolerance
    ids = np.empty(len(values), dtype=np.int64)
    ids[order] = np.concatenate(([0], np.cumsum(breaks)))
    # Clusters are contiguous in sorted order: compare each one's last and first value.
    first = np.concatenate(([0], np.flatnonzero(breaks)+1))
    last = np.concatenate((first[1:]-1, [len(ordered)-1]))
    wide = np.flatnonzero(ordered[last]-ordered[first] > tolerance)
    if len(wide):
        low, high = ordered[first[wide[0]]], ordered[last[wide[0]]]
        raise InputError(f"{axis} values {low:.6g}..{high:.6g} µm form one chain of steps "
                         f"no larger than position_tolerance_um={tolerance:g} but span more than it; "
                         f"the coordinate drifts or the tolerance is coarser than the scan step")
    return ids


def _positions(coordinates, group_by, tolerance, labels):
    """Return the position index of each frame, in order of first frame, and the keys used."""
    n = len(coordinates)
    if labels is not None:
        keys = list(labels)
    else:
        columns = [_clusters(coordinates[:, AXES.index(axis)], tolerance, axis) for axis in group_by]
        if n > 1 and group_by and all(np.isnan(coordinates[:, AXES.index(axis)]).all() for axis in group_by):
            raise InputError("no frame records any of the group_by coordinates; pass group_by=() to pool "
                             "every frame into one profile, or position_labels")
        keys = list(zip(*columns)) if columns else [()]*n
    index = {}
    for key in keys:
        index.setdefault(key, len(index))
    return np.array([index[key] for key in keys], dtype=np.int64)


def _position_coordinates(coordinates, position, n_positions, tolerance):
    """Mean member coordinate per axis, NaN if any member lacks it or members differ beyond tolerance."""
    counts = np.bincount(position, minlength=n_positions)[:, None]
    with np.errstate(invalid="ignore"):
        mean = np.zeros((n_positions, len(AXES)))
        np.add.at(mean, position, coordinates)
        mean /= counts
        low = np.full((n_positions, len(AXES)), np.inf)
        high = np.full((n_positions, len(AXES)), -np.inf)
        np.minimum.at(low, position, coordinates)
        np.maximum.at(high, position, coordinates)
        missing = np.zeros((n_positions, len(AXES)), dtype=bool)
        np.logical_or.at(missing, position, ~np.isfinite(coordinates))
        mean[missing | (high-low > tolerance)] = np.nan
    return mean


# --- grid ----------------------------------------------------------------------------------


def _energy_step(energies):
    """Lower median of gaps of at least 0.2 eV between sorted energies; zero when none."""
    gaps = np.diff(np.sort(energies))
    gaps = np.sort(gaps[gaps >= ENERGY_STEP_THRESHOLD_KEV])
    return float(gaps[(len(gaps)-1)//2]) if len(gaps) else 0.0


def _scan_energy_step(energies, position):
    """Lower median of the positions' nonzero energy steps; the step of all frames if none."""
    order = np.argsort(position, kind="stable")
    splits = np.flatnonzero(np.diff(position[order]))+1
    steps = np.sort([step for group in np.split(energies[order], splits) if (step := _energy_step(group)) > 0])
    return float(steps[(len(steps)-1)//2]) if len(steps) else _energy_step(energies)


def _automatic_grid(pixels, bounds, start, group, detector, frame_depths, energies, position, limit):
    e_max = float(energies.max())
    energy_step = _scan_energy_step(energies, position)
    y0, y1, x0, x1 = bounds
    midpoint = _round_igor([(x0+x1-1)/2, (y0+y1-1)/2])
    probes = roi_to_detector_pixels(np.array([midpoint, midpoint+[1, 0], midpoint+[0, 1]]), start, group)
    low, high, estimate = np.inf, -np.inf, 0.0
    for depth in np.unique(frame_depths):
        factor = _ray_factor(pixels, detector, depth)
        members = frame_depths == depth
        low = min(low, float(_q_from_factor(np.array([factor.min()]), energies[members].min())[0]))
        high = max(high, float(_q_from_factor(np.array([factor.max()]), energies[members].max())[0]))
        probe_q = _q_from_factor(_ray_factor(probes, detector, depth), e_max)
        estimate = max(estimate, abs(float(probe_q[1]-probe_q[0])), abs(float(probe_q[2]-probe_q[0])),
                       float(probe_q[0])*energy_step/e_max)
    step_est = Q_STEP_FACTOR*estimate
    if high <= low or not np.isfinite(step_est) or step_est <= 0:
        raise InputError("automatic Q span/spacing is degenerate; supply q_first, q_last and q_points")
    ratio = (high-low)/step_est
    if not np.isfinite(ratio) or ratio >= limit:
        raise InputError(f"automatic Q grid exceeds max_bins={limit}; supply a grid or explicitly raise max_bins")
    return low, high, int(_round_igor(ratio))+1, step_est, energy_step


# --- reduction -----------------------------------------------------------------------------


def q_scan(
    frames, *, geometry, metadata=None, monochromatic=None, monochromatic_reason=None,
    detector_index=None, detector_id=None, start=(0, 0), group=(1, 1), depth=None,
    roi=None, mask=None, dark=None, dark_metadata=None, normalization="i0",
    group_by=None, position_tolerance_um=0.1, position_labels=None,
    q_first=None, q_last=None, q_points=None, max_bins=DEFAULT_MAX_SCAN_BINS,
) -> QScan:
    """Reduce the monochromatic frames of an energy scan to one Q profile per sample position.

    Parameters
    ----------
    frames : lauelab.reconstruct.ScanReader or collections.abc.Sequence
        A reconstruction scan, expanded to every depth of every point in
        manifest order, then increasing depth index; every point must be
        complete. Or a sequence of 2D arrays, 34-ID-E HDF5 frame paths and
        :class:`~lauelab.indexing.ScanFrame` references.
    geometry : lauelab.indexing.Geometry or str or pathlib.Path
        Calibrated detector geometry in the 34-ID-E conventions.
    metadata : typing.Mapping or lauelab.indexing.FrameMetadata or collections.abc.Sequence or None
        Overlay on each frame's file metadata: one mapping for every frame or
        one per frame. Supplies energy, monitors and ``sample_position``.
    monochromatic, monochromatic_reason
        Beam declaration applied to every frame, as in :func:`q_distribution`.
    detector_index, detector_id : int or str or None
        Physical geometry slot or ID; every frame must use the same detector.
    start, group : tuple of int
        Full-detector (x,y) origin and grouping. Stored values take precedence.
    depth : float or collections.abc.Sequence of float or None
        Sample depth in µm for Q: one value for every frame or one per frame.
        It overrides stored depths; frames without either use zero.
    roi : tuple of int or None
        Half-open stored-image (y0,y1,x0,x1) for every frame.
    mask : numpy.ndarray or None
        Full-frame exclusion mask for every frame; nonzero excludes.
    dark, dark_metadata
        One dark image subtracted from every frame, checked against each frame.
    normalization : str or None
        'i0' (default), 'exposure', or 'none'/None, from each frame's metadata.
    group_by : collections.abc.Sequence of str or None
        Coordinates that define a position, from 'x', 'y', 'z' (recorded
        sample position) and 'depth'. None means all four; () pools every frame.
    position_tolerance_um : float
        Recorded coordinates closer than this along an axis are one value.
    position_labels : collections.abc.Sequence or None
        One str or int label per frame defining the positions instead of
        coordinates. Not combined with group_by.
    q_first, q_last, q_points
        Explicit uniform Q centers in 1/nm, as in :func:`q_distribution`; omit
        all three for the automatic scan grid.
    max_bins : int
        Upper limit of n_positions × n_q, default 20,000,000.

    Returns
    -------
    QScan
        Profiles per position, ordered by their first frame, and per-frame values.

    Raises
    ------
    InputError
        Invalid frames, metadata, grouping, selection, correction or grid; no
        selected pixel maps to the grid. Messages name the failing frame.

    Notes
    -----
    Each frame is dark-corrected, assigned to the nearest Q center and
    multiplied by its own normalization factor; a position's sums and
    occupancies are the totals over its frames, and its mean is their ratio.
    Frames whose selected pixels are all zero are included. No distortion,
    flat-field, solid-angle, polarization or Lorentz correction is applied.
    """
    limit = _count(max_bins, "max_bins")
    from lauelab.reconstruct import ScanReader

    input_kind = {"kind": "scan", "path": str(Path(frames.path).resolve())} if isinstance(frames, ScanReader) else {"kind": "sequence"}
    expanded = _expand(frames)
    n_frames = len(expanded)
    mode = "none" if normalization is None else normalization
    monochromatic = _declaration(monochromatic)
    tolerance = _number(position_tolerance_um, "position_tolerance_um", positive=True)
    if position_labels is not None:
        if group_by is not None:
            raise InputError("pass either group_by or position_labels, not both")
        labels = position_labels
        if isinstance(labels, (str, bytes)) or not isinstance(labels, (Sequence, np.ndarray)) or len(labels) != n_frames or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (str, Integral))
                                          for v in labels):
            raise InputError("position_labels must contain one str or int label per frame")
        labels = [v if isinstance(v, str) else int(v) for v in labels]
        group_by = ()
    else:
        labels = None
        group_by = AXES if group_by is None else group_by
        if isinstance(group_by, str) or not all(axis in AXES for axis in group_by) or len(set(group_by)) != len(group_by):
            raise InputError(f"group_by must be distinct names from {AXES}")
        group_by = tuple(group_by)
    supplied_all = [_metadata(value) for value in _per_frame(metadata, n_frames, "metadata")]
    depths_in = _per_frame(depth, n_frames, "depth")
    explicit_depth = depth is not None
    geometry, xml = _geometry(geometry)

    if mask is not None:
        mask = np.asarray(mask)
    dark_image, dark_info = None, None
    if dark is not None:
        dark_image, dark_processing, dark_effective, dark_info = _load_dark(dark, dark_metadata)
    elif dark_metadata is not None:
        raise InputError("dark_metadata requires a dark image")

    shape = slot = detector = selection = units = None
    energies, frame_depths = np.empty(n_frames), np.empty(n_frames)
    coordinates = np.full((n_frames, len(AXES)), np.nan)
    norms, records, prior, point_metadata = [], [], {}, {}
    for index, (frame, header) in enumerate(zip(expanded, _headers(expanded))):
        frame_shape, dtype, file_metadata, processing, identity = header
        label = _label(index, frame)
        try:
            supplied = supplied_all[index]
            effective, energy = _beam(file_metadata, supplied, None, monochromatic, monochromatic_reason)
            frame_start = _pair(processing.get("start", start), "start", 0)
            frame_group = _pair(processing.get("group", group), "group", 1)
            frame_slot, frame_detector = _detector(geometry, detector_index, detector_id, effective.get("detector_id"))
            if shape is None:
                shape, slot, detector, selection = frame_shape, frame_slot, frame_detector, (frame_start, frame_group)
                units = effective.get("intensity_units")
            elif (frame_shape, frame_start, frame_group) != (shape, *selection):
                raise InputError("every frame must have the same stored shape, start and group")
            elif frame_slot != slot:
                raise InputError("every frame must use the same detector")
            elif effective.get("intensity_units") != units:
                raise InputError("every frame must have the same intensity_units")
            end = (frame_start[0]+shape[1]*frame_group[0]-1, frame_start[1]+shape[0]*frame_group[1]-1)
            if end[0] >= detector.nx or end[1] >= detector.ny:
                raise InputError("stored frame start/group/shape exceeds detector bounds")
            recorded = processing.get("depth")
            used_depth = _number(depths_in[index], "depth") if explicit_depth else (
                _number(recorded, "stored depth") if recorded is not None else 0.0)
            sample = _sample(supplied, processing, file_metadata)
            norm = _normalization(mode, effective)
            if dark_image is not None:
                _match_dark(dark_image.shape, dark_processing, dark_effective, shape, frame_start,
                            frame_group, detector.detector_id, effective)
        except InputError as error:
            raise InputError(f"{label}: {error}") from error
        energies[index], frame_depths[index] = energy, used_depth
        coordinates[index] = (*sample, used_depth if explicit_depth else (np.nan if recorded is None else used_depth))
        norms.append(norm)
        if "prior_processing" in file_metadata:
            prior.setdefault(identity["path"], file_metadata.pop("prior_processing"))
        record = {"source": {**identity, "shape": list(frame_shape), "dtype": dtype.str}}
        if identity["kind"] == "scan_frame":
            # A point's metadata, including its monitor vectors, is the same for all its depths.
            point_metadata.setdefault(identity["path"], file_metadata)
        else:
            record["file_metadata"] = file_metadata
        if "sample_components" in processing:
            processing["sample_components"] = [None if np.isnan(v) else v for v in processing["sample_components"]]
        records.append({**record, "supplied_metadata": supplied, "file_processing": processing,
                        "depth_um": used_depth, "normalization": norm})

    start, group = selection
    bounds = _bounds(roi, shape)
    if mask is not None and (mask.shape != shape or mask.dtype.kind not in "biuf"):
        raise InputError("mask must be a full-frame real numeric exclusion array; no broadcasting/resizing")
    y0, y1, x0, x1 = bounds
    roi_index = np.arange((y1-y0)*(x1-x0))
    ys, xs = y0+roi_index//(x1-x0), x0+roi_index % (x1-x0)
    if mask is not None:
        kept = mask[ys, xs] == 0
        ys, xs, roi_index = ys[kept], xs[kept], roi_index[kept]
    if not len(ys):
        raise InputError("ROI has no unmasked pixels")
    pixels = roi_to_detector_pixels(np.column_stack((xs, ys)), start, group)
    # Pixels are processed in the same ROI blocks as q_distribution, so a
    # one-frame scan reproduces its floating-point sums exactly.
    blocks = np.searchsorted(roi_index, np.arange(0, (y1-y0)*(x1-x0)+_BLOCK_PIXELS, _BLOCK_PIXELS))
    blocks = [slice(a, b) for a, b in zip(blocks[:-1], blocks[1:]) if b > a]

    position = (np.zeros(n_frames, dtype=np.int64) if not group_by and labels is None
                else _positions(coordinates, group_by, tolerance, labels))
    n_positions = int(position.max())+1
    centers_coordinates = _position_coordinates(coordinates, position, n_positions, tolerance)

    automatic = q_first is None and q_last is None and q_points is None
    step_est = energy_step = None
    if automatic:
        q_first, q_last, n, step_est, energy_step = _automatic_grid(
            pixels, bounds, start, group, detector, frame_depths, energies, position, limit)
    else:
        if any(v is None for v in (q_first, q_last, q_points)):
            raise InputError("supply q_first, q_last and q_points together")
        q_first, q_last = _number(q_first, "q_first"), _number(q_last, "q_last")
        n = _count(q_points, "q_points")
    if n < 2 or q_first < 0 or q_last <= q_first:
        raise InputError("Q grid needs >=2 centers and 0 <= q_first < q_last; supply an explicit grid")
    if n_positions*n > limit:
        raise InputError(f"{n_positions} positions × {n} Q centers exceed max_bins={limit}; explicitly raise the limit")
    step = (q_last-q_first)/(n-1)
    if q_first+step <= q_first or q_last-step >= q_last:
        raise InputError("Q spacing is not representable in float64")

    sums = np.zeros((n_positions, n))
    counts = np.zeros((n_positions, n), dtype=np.int64)
    bad = np.zeros((n_positions, n), dtype=np.int64)
    frame_pixels = np.zeros(n_frames, dtype=np.int64)
    factors = np.array([norm["factor"] for norm in norms])
    zero_frames, empty_frames, current, factor = [], [], None, None
    # Frames are processed in order of depth (stable), so each depth's ray
    # factors are calculated once and held one depth at a time.
    for index in np.argsort(frame_depths, kind="stable"):
        frame = expanded[index]
        label = _label(index, frame)
        if frame_depths[index] != current:
            current = frame_depths[index]
            factor = _ray_factor(pixels, detector, current)
        try:
            image = _pixels(frame)
        except (OSError, KeyError, ValueError, IndexError, TypeError) as error:
            raise InputError(f"cannot read {label}: {error}") from error
        if image.shape != shape or image.dtype.str != records[index]["source"]["dtype"]:
            raise InputError(f"{label} changed between reading its header and its pixels")
        records[index]["source"] = {**records[index]["source"], **_identity(image, {})}
        frame_sums, frame_counts, frame_bad = np.zeros(n), np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
        try:
            with np.errstate(over="raise", invalid="ignore", divide="raise"):
                for block in blocks:
                    q = _q_from_factor(factor[block], energies[index])
                    kept, indices = _assign(q, q_first, q_last, step, n)
                    _accumulate(image, dark_image, ys[block][kept], xs[block][kept], indices,
                                frame_sums, frame_counts, frame_bad)
                values = image[ys, xs].astype(np.float64)
                if dark_image is not None:
                    values -= dark_image[ys, xs].astype(np.float64)
                if not values.any():
                    zero_frames.append(int(index))
                p = position[index]
                sums[p] += frame_sums*factors[index]
                counts[p] += frame_counts
                bad[p] += frame_bad
        except FloatingPointError as error:
            raise InputError(f"{label}: finite intensity arithmetic overflows float64") from error
        except InputError as error:
            raise InputError(f"{label}: {error}") from error
        frame_pixels[index] = int(frame_counts.sum())
        if not frame_pixels[index]:
            empty_frames.append(int(index))
    if not counts.any():
        raise InputError("no selected pixels map to the requested Q grid")
    sums[bad > 0] = np.nan
    means = np.full((n_positions, n), np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)

    maps = []
    if xml is not None:
        try:
            maps = [node.text for node in ET.fromstring(xml).findall(".//{*}distortionMap") if node.text]
        except ET.ParseError:
            pass  # Native Geometry also supports the tagged text format.
    calibration = {name: getattr(detector, name) for name in (
        "nx", "ny", "size_x", "size_y", "detector_id", "translation", "rotation_vector", "rotation")}
    roi_pixels = (y1-y0)*(x1-x0)
    provenance = {
        "algorithm": "EnergyScansN-scan-v1", "lauelab_version": version("lauelab"),
        "hc_kev_nm": HC_KEV_NM, "arithmetic_dtype": "float64",
        "input": input_kind,
        "beam": {"monochromatic": True, "declaration": monochromatic, "reason": monochromatic_reason},
        "geometry": {"path": str(geometry.path), "xml": xml, "detector_index": slot,
                     "calibration": calibration, "length_units": "um",
                     "unapplied_distortion_maps": maps,
                     "xml_unavailable_reason": "non-XML geometry; numerical calibration retained" if xml is None else None},
        "selection": {"shape": list(shape), "start": start, "group": group, "roi": bounds,
                      "depth": "explicit" if explicit_depth else "stored, else zero"},
        "positions": {"group_by": list(group_by), "tolerance_um": tolerance, "labels": labels,
                      "order": "first frame"},
        "mask": None if mask is None else _identity(mask, {"kind": "exclusion_mask"}),
        "dark": dark_info,
        "normalization": {"mode": norms[0]["mode"], "intensity_units": units},
        "grid": {"automatic": automatic, "first_nm_inv": q_first, "last_nm_inv": q_last,
                 "points": n, "step_nm_inv": step, "estimated_step_nm_inv": step_est,
                 "energy_step_kev": energy_step, "step_factor": Q_STEP_FACTOR if automatic else None,
                 "energy_step_threshold_kev": ENERGY_STEP_THRESHOLD_KEV if automatic else None,
                 "rounding": "half-away-from-zero", "max_bins": limit},
        "diagnostics": {"frame_count": n_frames, "roi_pixel_count": roi_pixels,
                        "masked_pixel_count": roi_pixels-len(ys),
                        "assigned_pixel_count": int(frame_pixels.sum()),
                        "outside_grid_pixel_count": n_frames*len(ys)-int(frame_pixels.sum()),
                        "nonfinite_pixel_count": int(bad.sum()),
                        "all_zero_frames": sorted(zero_frames), "frames_outside_grid": sorted(empty_frames)},
        "corrections": {"dark_subtraction": dark is not None, "distortion": False,
                        "flat_field": False, "solid_angle": False, "polarization": False,
                        "lorentz": False, "background_estimation": False},
        "prior_processing": prior,
        "point_metadata": point_metadata,
        "frames": records,
        "validation_evidence": "analytic and source-derived Python tests; no Igor-runtime or measured-data validation",
    }
    return QScan(
        np.linspace(q_first, q_last, n), means, sums, counts, bad,
        centers_coordinates[:, :3], centers_coordinates[:, 3], np.bincount(position, minlength=n_positions),
        position, energies, frame_depths, coordinates[:, :3], factors, frame_pixels, provenance,
    )
