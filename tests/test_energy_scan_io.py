# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Standalone Q-scan files: round trip, publication and malformed-file checks."""

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from conftest import requires_liblaue
from lauelab.energy import QScan, load_q_scan, q_scan, save_q_scan, validate_q_scan_file
from lauelab.energy import _scan_layout as layout
from lauelab.indexing import InputError, load_mask
from tests.data.energy.generate import ROI

pytestmark = requires_liblaue
DATA = Path(__file__).parent/"data/energy"


@pytest.fixture(scope="module")
def result():
    metadata = [{"energy_kev": energy, "sample_position": (x, 0., 0.), "i0_gain": gain}
                for energy, x, gain in ((12.0, 0., None), (12.1, 0., 2e9), (12.0, 1., None))]
    metadata = [{name: value for name, value in m.items() if value is not None} for m in metadata]
    return q_scan([DATA/"rings.h5"]*3, geometry=DATA/"geometry.xml", dark=DATA/"dark.h5",
                  mask=load_mask(DATA/"mask.h5"), roi=ROI, metadata=metadata)


@pytest.fixture
def saved(tmp_path, result):
    return save_q_scan(result, tmp_path/"scan.h5")


def test_round_trip_is_standalone_and_uses_the_layout_table(result, saved):
    validate_q_scan_file(saved)
    loaded = load_q_scan(saved)
    assert loaded.provenance == result.provenance
    for _, (name, *_) in layout.ARRAYS.items():
        np.testing.assert_array_equal(getattr(loaded, name), getattr(result, name))
        assert not getattr(loaded, name).flags.writeable
    with h5py.File(saved) as source:
        assert source.attrs["format"] == layout.FORMAT and source.attrs["version"] == 1
        assert set(source) == {"q_nm_inv", "profiles", "positions", "frames", "parameters", "geometry", "provenance"}
        assert source["profiles/intensity_mean"].attrs["units"] == "unspecified"
        assert source["frames/energy_kev"].attrs["units"] == "keV"
        np.testing.assert_array_equal(source["frames/i0_gain"][...], [1e9, 2e9, 1e9])
        assert "entry1" not in source
    assert loaded.frame_normalization_factor[1] == result.frame_normalization_factor[0]/2


def test_existing_destination_requires_overwrite(result, saved):
    with pytest.raises(FileExistsError):
        save_q_scan(result, saved)
    assert save_q_scan(result, saved, overwrite=True) == saved
    with pytest.raises(TypeError, match="QScan"):
        save_q_scan(object(), saved.with_name("other.h5"))


def _corrupt(path, edit):
    with h5py.File(path, "a") as target:
        edit(target)


def _replace(path, name, values):
    def edit(target):
        units = target[name].attrs.get("units")
        del target[name]
        target.create_dataset(name, data=values)
        if units is not None:
            target[name].attrs["units"] = units
    _corrupt(path, edit)


@pytest.mark.parametrize("name, change, message", [
    ("positions/frame_count", lambda v: v+1, "frame_count"),
    ("frames/position_index", lambda v: np.where(v == 0, 5, v), "existing position"),
    ("frames/normalization_factor", lambda v: v*2, "normalization"),
    ("frames/i0_counts", lambda v: v+1, "normalization"),
    ("frames/pixel_count", lambda v: v+1, "occupancy"),
    ("profiles/intensity_mean", lambda v: v+1, "mean intensity"),
    ("profiles/pixel_count", lambda v: np.where(v > 0, v+1, v), "mean intensity|occupancy"),
    ("q_nm_inv", lambda v: v*1.01, "disagree"),
    ("parameters/roi", lambda v: v+1, "disagrees with scientific provenance|ROI"),
    ("frames/energy_kev", lambda v: v+0.5, "frame_energy_kev"),
    ("frames/depth_um", lambda v: v+100, "frame_depth_um"),
    ("frames/sample_position_um", lambda v: v+42, "frame_sample_position_um"),
    ("positions/sample_position_um", lambda v: v+42, "position coordinates"),
])
def test_inconsistent_arrays_are_refused(saved, name, change, message):
    with h5py.File(saved) as source:
        values = change(source[name][...])
    _replace(saved, name, values)
    with pytest.raises(InputError, match=message):
        validate_q_scan_file(saved)
    with pytest.raises(InputError):
        load_q_scan(saved)


def test_consistently_relabelled_positions_are_refused(saved):
    # Exchange the two positions in every array: totals and occupancies still
    # agree, but positions are numbered in order of their first frame.
    with h5py.File(saved) as source:
        values = {name: source[name][...] for name in (
            "profiles/intensity_mean", "profiles/intensity_sum", "profiles/pixel_count",
            "profiles/nonfinite_pixel_count", "positions/sample_position_um", "positions/depth_um",
            "positions/frame_count")}
        index = source["frames/position_index"][...]
    assert index.tolist() == [0, 0, 1]
    for name, array in values.items():
        _replace(saved, name, array[::-1])
    _replace(saved, "frames/position_index", 1-index)
    with pytest.raises(InputError, match="frame_position_index disagrees"):
        validate_q_scan_file(saved)


def test_a_partly_recorded_supplied_position_round_trips(tmp_path):
    metadata = [{"energy_kev": 12.0, "sample_position": (1.0, 2.0, np.nan), "i0_counts": 1e5}]*2
    result = q_scan([DATA/"rings.h5"]*2, geometry=DATA/"geometry.xml", roi=ROI, metadata=metadata,
                    group_by=("x", "y"))
    loaded = load_q_scan(save_q_scan(result, tmp_path/"nan.h5"))
    np.testing.assert_array_equal(loaded.sample_position_um, [[1.0, 2.0, np.nan]])


def test_units_dtype_version_and_provenance_are_checked(tmp_path, result):
    cases = {
        "units": lambda t: t["frames/energy_kev"].attrs.__setitem__("units", "eV"),
        "dtype": lambda t: (t.__delitem__("frames/pixel_count"), t.create_dataset("frames/pixel_count", data=np.zeros(3, np.float64))),
        "version": lambda t: t.attrs.__setitem__("version", 2),
        "provenance": lambda t: t["provenance/json"].__setitem__((), json.dumps({"normalization": {"mode": "i0"}})),
        "missing": lambda t: t.__delitem__("frames/depth_um"),
    }
    for case, edit in cases.items():
        path = save_q_scan(result, tmp_path/f"{case}.h5")
        _corrupt(path, edit)
        with pytest.raises(InputError):
            validate_q_scan_file(path)


def test_allocation_guard_is_checked_before_reading_arrays(saved, result):
    size = result.intensity_mean.size
    validate_q_scan_file(saved, max_bins=size)
    with pytest.raises(InputError, match="exceed max_bins"):
        load_q_scan(saved, max_bins=size-1)


def test_saving_requires_complete_scan_provenance(tmp_path, result):
    values = {name: getattr(result, name) for _, (name, *_) in layout.ARRAYS.items()}
    with pytest.raises(InputError, match="complete provenance from q_scan"):
        save_q_scan(QScan(**values, provenance={"normalization": {"mode": "none"}}), tmp_path/"bare.h5")
    assert not list(tmp_path.glob("*.partial"))


def test_documented_layout_paths_match_registry():
    import re
    text = (Path(__file__).parents[1]/"docs/development/energy-format.md").read_text()
    section = text[text.index("## Q-scan format"):]
    paths = set(re.findall(r"\| `((?:q_nm_inv|profiles|positions|frames|parameters)[^`]*)` \|", section))
    expected = {*layout.ARRAYS, *layout.FRAME_NORMALIZATION,
                *(path for path in layout.SETTINGS if path.startswith("parameters/"))}
    assert paths == expected
