# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Scan refinement of an indexing-results file, in this process and in workers."""

import h5py
import numpy as np
import pytest

from lauelab.indexing import InputError
from lauelab.strain import (
    StrainDataset,
    StrainRefiner,
    load_strain_results,
)
from strain_cases import assert_same_result, indexing_file


def test_scan_records_exact_parent_rows_in_selection_order(tmp_path):
    path, geometry, crystal, expected = indexing_file(tmp_path)
    refiner = StrainRefiner(crystal, geometry=geometry)
    scan = refiner.refine_scan(path, patterns=(1, 2), frame_ids=["p-2", "p-0"])
    assert not scan.stopped and scan.path is None
    keys = [(r.frame_id, r.pattern_index, r.status) for r in scan.results]
    assert keys == [
        ("p-0", 1, "converged"),
        ("p-0", 2, "invalid_input"),
        ("p-2", 1, "converged"),
        ("p-2", 2, "invalid_input"),
    ]
    selections = [r.measurements.provenance["selection"] for r in scan.results]
    assert [s["source_pattern_row"] for s in selections] == [1, 2, 7, 8]
    assert [s["frame_index"] for s in selections] == [0, 0, 2, 2]
    assert [s["depth"] for s in selections] == [0, 0, 125, 125]
    assert len(scan.results[1].kept) == 0
    # The results file stores float32 centroids, as in test_strain_inputs.
    np.testing.assert_allclose(scan.results[2].tensor_in("crystal"), expected, atol=2e-7)
    source = scan.results[0].measurements.provenance["source"]
    with h5py.File(path) as handle:
        assert source["frame_id_dtype"] == "text"
        assert source["indexing_method"] == handle["run"].attrs["program"]
    best = refiner.refine_scan(path)
    assert [(r.frame_id, r.pattern_index) for r in best.results] == [
        ("p-0", 0),
        ("p-1", 0),
        ("p-2", 0),
    ]


def test_worker_processes_give_results_identical_to_one_process(tmp_path):
    path, geometry, crystal, _ = indexing_file(tmp_path, frame_ids=(10, 11, 12))
    # Embedded source geometry: each worker loads it from the indexing file.
    refiner = StrainRefiner(crystal, max_residual_deg=0.5)
    serial = refiner.refine_scan(path, patterns="all", output=tmp_path / "serial.h5")
    progress = []
    parallel = refiner.refine_scan(
        path,
        patterns="all",
        workers=3,
        chunk_size=2,
        on_progress=lambda done, total: progress.append((done, total)),
        output=tmp_path / "parallel.h5",
    )
    assert len(serial.results) == len(parallel.results) == 9
    for a, b in zip(serial.results, parallel.results):
        assert_same_result(a, b)
    assert sorted(progress) == progress and progress[-1] == (9, 9)
    assert {done for done, _ in progress} <= {2, 4, 6, 8, 9, 1, 3, 5, 7}
    for a, b in zip(load_strain_results(serial.path), load_strain_results(parallel.path)):
        assert_same_result(a, b)


@pytest.mark.parametrize("workers", [1, 2])
def test_stop_request_ends_dispatch_and_writes_nothing(tmp_path, workers):
    path, _, crystal, _ = indexing_file(tmp_path)
    calls = []

    def should_stop():
        calls.append(None)
        return len(calls) > 1

    scan = StrainRefiner(crystal).refine_scan(
        path,
        patterns="all",
        workers=workers,
        chunk_size=1,
        should_stop=should_stop,
        output=tmp_path / "strain.h5",
    )
    assert scan.stopped and scan.path is None
    assert 1 <= len(scan.results) < 9
    rows = [r.measurements.provenance["selection"]["source_pattern_row"] for r in scan.results]
    assert rows == sorted(rows)
    assert not (tmp_path / "strain.h5").exists()
    assert not list(tmp_path.glob("*.partial"))


def test_output_protections_apply_before_any_fit(tmp_path):
    path, _, crystal, _ = indexing_file(tmp_path)
    refiner = StrainRefiner(crystal)
    existing = tmp_path / "strain.h5"
    existing.write_bytes(b"user artifact")

    def fail(*_):
        raise AssertionError("no pattern should be fitted")

    with pytest.raises(FileExistsError):
        refiner.refine_scan(path, output=existing, on_progress=fail)
    assert existing.read_bytes() == b"user artifact"
    with pytest.raises(InputError, match="separate destination"):
        refiner.refine_scan(path, output=path, overwrite=True, on_progress=fail)
    scan = refiner.refine_scan(path, output=existing, overwrite=True)
    assert len(load_strain_results(scan.path)) == 3


@pytest.mark.parametrize(
    "options",
    [
        {"workers": 0},
        {"chunk_size": 0},
        {"on_progress": 1},
        {"should_stop": "no"},
        {"patterns": "first"},
        {"frame_ids": ["missing"]},
    ],
)
def test_invalid_scan_options_are_errors(tmp_path, options):
    path, _, crystal, _ = indexing_file(tmp_path)
    with pytest.raises(InputError):
        StrainRefiner(crystal).refine_scan(path, **options)


def test_scan_reads_only_indexing_results_files(tmp_path):
    _, geometry, crystal, _ = indexing_file(tmp_path)
    with pytest.raises(InputError, match="HDF5"):
        StrainRefiner(crystal).refine_scan(tmp_path / "index.xml")


def test_empty_selection_writes_an_empty_columnar_file(tmp_path):
    path, _, crystal, _ = indexing_file(tmp_path)
    scan = StrainRefiner(crystal).refine_scan(path, frame_ids=[], output=tmp_path / "empty.h5")
    assert scan.results == ()
    with StrainDataset.open(scan.path) as dataset:
        assert len(dataset) == 0
        assert dataset.frame_id.shape == (0,) and dataset.tensors().shape == (0, 3, 3)
    with h5py.File(scan.path) as source:
        assert source["results/reflection_offsets"][...].tolist() == [0]
        assert len(source["reflections/kept"]) == 0
        assert h5py.check_string_dtype(source["results/frame_id"].dtype) is not None
    assert load_strain_results(scan.path) == []


@pytest.mark.parametrize("workers", [1, 2])
def test_a_stop_request_after_the_last_task_leaves_a_complete_scan(tmp_path, workers):
    path, geometry, crystal, _ = indexing_file(tmp_path)
    progress = []

    def on_progress(done, total):
        progress.append(done)

    scan = StrainRefiner(crystal, geometry=geometry).refine_scan(
        path,
        patterns="all",
        workers=workers,
        chunk_size=2,
        on_progress=on_progress,
        # True only once every pattern has been reported fitted.
        should_stop=lambda: progress[-1:] == [9],
        output=tmp_path / "strain.h5",
    )
    assert not scan.stopped and len(scan.results) == 9
    assert scan.path == tmp_path / "strain.h5" and scan.path.exists()


OLD_STYLE_GEOMETRY = (
    "$filetype\tgeometryFileN\n"
    "$Ndetectors\t1\n"
    "$d0_Nx\t2048\n"
    "$d0_Ny\t2048\n"
    "$d0_sizeX\t400\n"
    "$d0_sizeY\t400\n"
    "$d0_R\t{0,0,0}\n"
    "$d0_P\t{0,0,-100}\n"
    "$d0_detectorID\tSTRAIN-SYNTHETIC\n"
)


@pytest.mark.parametrize("kind", ["xml", "old_style", "embedded"])
def test_workers_use_the_geometry_loaded_by_this_process(tmp_path, kind):
    from lauelab.indexing import Geometry
    from lauelab.visualization import load_results

    path, geometry, crystal, _ = indexing_file(tmp_path, frame_ids=(10, 11, 12))
    if kind == "old_style":
        file = tmp_path / "geometry.txt"
        file.write_text(OLD_STYLE_GEOMETRY)
        geometry = Geometry(file)
    elif kind == "embedded":
        # The geometry stored in the indexing file, read through a temporary file.
        geometry = load_results(path).geometry
        assert hasattr(geometry, "_temporary_directory")
    refiner = StrainRefiner(crystal, geometry=geometry)
    serial = refiner.refine_scan(path, patterns="all")
    expected = None if kind == "embedded" else str(geometry.path)
    assert {r.measurements.provenance.get("geometry_path", expected) for r in serial.results} == {
        expected
    }
    # The calibration file changes and then disappears after loading.
    geometry.path.write_text(geometry.path.read_text().replace("-100", "-90"))
    first = refiner.refine_scan(path, patterns="all", workers=2, chunk_size=2)
    geometry.path.unlink()
    second = refiner.refine_scan(path, patterns="all", workers=3, chunk_size=1)
    for parallel in (first, second):
        assert len(parallel.results) == 9
        for a, b in zip(serial.results, parallel.results):
            assert_same_result(a, b)
            assert a.measurements.provenance == b.measurements.provenance


@pytest.fixture
def hashes(monkeypatch):
    """Count SHA-256 computations of indexing files in this process."""
    import lauelab.strain._inputs as inputs

    monkeypatch.setattr(inputs, "_DIGESTS", type(inputs._DIGESTS)())
    calls = []
    original = inputs._sha256

    def counted(handle):
        calls.append(handle.name)
        return original(handle)

    monkeypatch.setattr(inputs, "_sha256", counted)
    return calls


def test_refitting_an_unchanged_file_does_not_hash_it_again(tmp_path, hashes):
    import hashlib
    import os

    path, geometry, crystal, _ = indexing_file(tmp_path)
    refiner = StrainRefiner(crystal, geometry=geometry)
    first = refiner.refine(path, frame_id="p-1", pattern=1)
    again = refiner.refine(path, frame_id="p-1", pattern=1)
    assert len(hashes) == 1
    assert_same_result(first, again)
    old = first.measurements.provenance["source"]["sha256"]
    assert old == hashlib.sha256(path.read_bytes()).hexdigest()
    # Atomic replacement by a file with other centroids.
    other = tmp_path / "other"
    other.mkdir()
    replacement, _, _, _ = indexing_file(other, outlier_px=5)
    os.replace(replacement, path)
    changed = refiner.refine(path, frame_id="p-1", pattern=1)
    new = changed.measurements.provenance["source"]["sha256"]
    assert len(hashes) == 2
    assert new == hashlib.sha256(path.read_bytes()).hexdigest() != old
    assert not np.array_equal(changed.measurements.xy, first.measurements.xy)


def test_workers_reuse_the_fingerprint_of_this_process(tmp_path, hashes, monkeypatch):
    import lauelab.strain._inputs as inputs

    path, _, crystal, _ = indexing_file(tmp_path)
    # Workers that hashed the file again would record its real SHA-256.
    monkeypatch.setattr(inputs, "_sha256", lambda handle: hashes.append(1) or "f" * 64)
    scan = StrainRefiner(crystal).refine_scan(path, patterns="all", workers=3, chunk_size=1)
    assert len(hashes) == 1
    assert {r.measurements.provenance["source"]["sha256"] for r in scan.results} == {"f" * 64}


def test_a_worker_refuses_a_file_other_than_the_one_fingerprinted(tmp_path):
    from lauelab.strain._inputs import _Source

    path, _, _, _ = indexing_file(tmp_path)
    context = _Source(path)
    identity = context.file_identity
    assert identity[2] == path.stat().st_size
    with pytest.raises(InputError, match="changed"):
        _Source(path, expected=((identity[0], identity[1] + 1) + identity[2:], "0" * 64))
    assert _Source(path, expected=(identity, "0" * 64)).info["sha256"] == "0" * 64


def test_workers_keep_coordinator_resolved_geometry_from_path_attribute(tmp_path):
    import h5py

    path, geometry, crystal, _ = indexing_file(tmp_path, frame_ids=(10, 11, 12))
    # Force geometry resolution through /geometry's path attribute instead of embedded XML.
    with h5py.File(path, "r+") as target:
        del target["geometry/xml"]
    geometry_text = geometry.path.read_text()

    def run_and_delete(workers):
        deleted = []

        def stop():
            if not deleted:
                deleted.append(True)
                geometry.path.unlink()
            return False

        return StrainRefiner(crystal).refine_scan(
            path, patterns=(1,), workers=workers, chunk_size=1, should_stop=stop
        )

    serial = run_and_delete(workers=1)
    assert all(r.status == "converged" for r in serial.results)
    geometry.path.write_text(geometry_text)
    parallel = run_and_delete(workers=2)
    assert all(r.status == "converged" for r in parallel.results)
    for a, b in zip(serial.results, parallel.results):
        assert_same_result(a, b)
        assert a.measurements.provenance == b.measurements.provenance

    # Also verify the converse: when the coordinator resolves NO geometry,
    # workers do not pick up a geometry file that appears afterward.
    def run_and_restore(workers):
        restored = []

        def stop():
            if not restored:
                restored.append(True)
                geometry.path.write_text(geometry_text)
            return False

        return StrainRefiner(crystal).refine_scan(
            path, patterns=(1,), workers=workers, chunk_size=1, should_stop=stop
        )

    assert not geometry.path.exists()
    serial_none = run_and_restore(workers=1)
    geometry.path.unlink()
    parallel_none = run_and_restore(workers=2)
    assert all(r.status == "invalid_input" for r in serial_none.results)
    assert all(r.status == "invalid_input" for r in parallel_none.results)
    for a, b in zip(serial_none.results, parallel_none.results):
        assert a.message == b.message


def test_symlink_switch_during_load_cannot_mix_measurements_and_sha256(
    tmp_path, monkeypatch
):
    import hashlib
    import lauelab.visualization.results as vis_results
    from lauelab.strain._inputs import _Source

    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    cat_a, _, _, _ = indexing_file(dir_a, frame_ids=("a0", "a1", "a2"))
    cat_b, _, _, _ = indexing_file(dir_b, frame_ids=("b0", "b1", "b2"))
    link = tmp_path / "current.h5"
    link.symlink_to(cat_a)

    real_load = vis_results._load_results_handle

    def switching_load(source, path, **kwargs):
        # Flip the symlink to B right when loading, then restore A afterward.
        link.unlink()
        link.symlink_to(cat_b)
        try:
            return real_load(source, path, **kwargs)
        finally:
            link.unlink()
            link.symlink_to(cat_a)

    monkeypatch.setattr(vis_results, "_load_results_handle", switching_load)
    context = _Source(link)
    assert context.frame_ids == ("a0", "a1", "a2")
    assert context.info["path"] == str(cat_a.resolve())
    assert context.info["sha256"] == hashlib.sha256(cat_a.read_bytes()).hexdigest()
