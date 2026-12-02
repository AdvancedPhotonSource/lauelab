# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Shared defaults, derived values and per-row remainders of version-2 provenance.

A version-2 file stores each fit's provenance as the changes to a set of
defaults: values shared by most fits (``*_common_json``), values shared by
the fits of one frame (``frame_selection_json``), and values that the typed
columns of the same row already contain (derived values). Reading merges them
back into the exact parsed provenance of each fit.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from lauelab.indexing.errors import InputError
from ._layout import ABSENT

# Measurement keys rebuilt from the row's columns.
MEASUREMENT_DERIVED = ("centroid_sha256", "depth_um")
# Selection keys rebuilt from the row's columns.
SELECTION_DERIVED = (
    "frame_id",
    "frame_index",
    "source_pattern_row",
    "sample_position",
    "depth",
    "source_peak_indices",
)
# Fit keys rebuilt from the row's columns.
FIT_DERIVED = ("initial_reciprocal",)
# Fit keys stored as float64 datasets of /provenance, NaN where a row has no
# such value or one that is not a finite float of this shape.
FIT_TYPED = {
    "effective_initial_parameters_nm_deg": (6,),
    "effective_initial_rotation": (3, 3),
    "optimality": (),
}


def same(a, b):
    """Return whether two parsed JSON values are identical, type included."""
    # Python equality is fast but treats 1, 1.0 and True, or 0.0 and -0.0, as
    # equal; repr tells them apart, and also differs for dicts in another key
    # order, which JSON text then decides.
    if a is b:
        return True
    if type(a) is not type(b) or a != b:
        return False
    return (
        not isinstance(a, (dict, list, float))
        or repr(a) == repr(b)
        or json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    )


def reject_reserved(value, where):
    if ABSENT in value:
        raise InputError(f"{where} provenance cannot contain the reserved key {ABSENT!r}")


def choose_defaults(dicts, exclude=()):
    """Return, for each key, the value that more than half of the dicts contain."""
    counts = {}
    for d in dicts:
        for key, value in d.items():
            if key not in exclude:
                # repr is unique for parsed JSON in one key order; the same value
                # in another key order only counts separately.
                entry = counts.setdefault(key, {}).setdefault(repr(value), [0, value])
                entry[0] += 1
    defaults = {}
    for key, entries in counts.items():
        count, value = max(entries.values(), key=lambda entry: entry[0])
        if 2 * count > len(dicts):
            defaults[key] = value
    return defaults


def remainder(value, defaults):
    """Return the keys of ``value`` that differ from ``defaults``.

    A default key that ``value`` lacks is listed under ``ABSENT``, so that a
    missing key and a null value stay distinct.
    """
    row = {k: v for k, v in value.items() if k not in defaults or not same(v, defaults[k])}
    absent = sorted(k for k in defaults if k not in value)
    if absent:
        row[ABSENT] = absent
    return row


def merge(defaults, row, where):
    """Return ``defaults`` changed by one parsed remainder; the inverse of remainder."""
    if not isinstance(row, dict):
        raise InputError(f"{where} provenance must be a JSON object")
    row = dict(row)
    absent = row.pop(ABSENT, [])
    if (
        not isinstance(absent, list)
        or any(not isinstance(key, str) for key in absent)
        or len(set(absent)) != len(absent)
        or not set(absent) <= defaults.keys()
        or set(absent) & row.keys()
    ):
        raise InputError(
            f"{where} provenance: {ABSENT} must list distinct default keys that the row does not set"
        )
    merged = {k: v for k, v in defaults.items() if k not in absent}
    merged.update(row)
    return merged


def _number(value):
    return None if np.isnan(value) else float(value)


def measurement_derived(xy, depth):
    """Return the measurement keys implied by a row's centroids and parent depth."""
    return {
        "centroid_sha256": hashlib.sha256(
            np.ascontiguousarray(xy, dtype=np.float64).tobytes()
        ).hexdigest(),
        "depth_um": _number(depth),
    }


def selection_derived(frame_id, frame_index, row, sample_position, depth, peaks):
    """Return the selection keys implied by a row's parent columns and peaks."""
    return {
        "frame_id": frame_id,
        "frame_index": int(frame_index),
        "source_pattern_row": int(row),
        "sample_position": [_number(x) for x in sample_position],
        "depth": _number(depth),
        "source_peak_indices": np.asarray(peaks).tolist(),
    }


def fit_derived(initial_reciprocal):
    """Return the fit keys implied by a row's starting lattice."""
    initial = np.asarray(initial_reciprocal, dtype=np.float64)
    return {"initial_reciprocal": None if np.isnan(initial).all() else initial.tolist()}


def typed_value(value, shape):
    """Return ``value`` as float64 when it is a finite float array of ``shape``, else None."""

    def floats(x, shape):
        if not shape:
            return type(x) is float and np.isfinite(x)
        return (
            type(x) is list
            and len(x) == shape[0]
            and all(floats(item, shape[1:]) for item in x)
        )

    return np.array(value, dtype=np.float64) if floats(value, shape) else None
