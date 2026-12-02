# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Columnar strain-results files (format version 2) and StrainDataset."""

import csv
from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from lauelab.indexing import InputError
from lauelab.strain import (
    StrainDataset,
    StrainRefiner,
    export_strain_csv,
    load_strain_results,
    refine_deviatoric,
    save_strain_results,
)
from strain_cases import HKL, assert_same_result, case, indexing_file


def scan(tmp_path, *, refiner_options=None, **options):
    path, geometry, crystal, _ = indexing_file(tmp_path, outlier_px=5)
    refiner = StrainRefiner(crystal, **(refiner_options or {}))
    options.setdefault("patterns", "all")
    result = refiner.refine_scan(path, output=tmp_path / "strain.h5", **options)
    return result, refiner, path


def test_scan_file_round_trips_every_result_and_cutoff_evidence(tmp_path):
    written, _, source = scan(tmp_path, refiner_options={"max_residual_deg": 0.05})
    results = written.results
    assert [r.status for r in results[:3]] == [
        "insufficient_support",
        "converged",
        "invalid_input",
    ]
    assert not results[1].kept[-1] and results[1].kept[:-1].all()
    for original, loaded in zip(results, load_strain_results(written.path)):
        assert_same_result(original, loaded)
        assert loaded.provenance == original.provenance
        assert loaded.measurements.provenance == original.measurements.provenance
    with StrainDataset.open(written.path) as dataset:
        assert len(dataset) == 9 and dataset.coordinates == "beamline"
        assert dataset.fit["max_residual_deg"] == 0.05
        assert dataset.fit["min_reflections"] is None
        assert dataset.source["indexing_path"] == str(source.resolve())
        assert dataset.source["crystal_name"] == "controlled"
        assert dataset.frame_id.tolist() == [f"p-{i}" for i in range(3) for _ in range(3)]
        assert dataset.frame_index.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        assert dataset.pattern_index.tolist() == [0, 1, 2] * 3
        assert dataset.source_pattern_row.tolist() == list(range(9))
        np.testing.assert_array_equal(dataset.depths, [0] * 3 + [40] * 3 + [125] * 3)
        assert dataset.status.tolist() == [r.status for r in results]
        np.testing.assert_array_equal(dataset.success, [r.success for r in results])
        for name in (
            "principal_strains",
            "von_mises_strain",
            "max_shear_strain",
            "rms_error_deg",
            "rms_kept_error_deg",
            "condition_number",
            "n_reflections_input",
            "n_reflections_kept",
            "trim_skipped",
            "cell_parameters",
            "rotation",
            "reciprocal",
        ):
            np.testing.assert_array_equal(
                getattr(dataset, name), [getattr(r, name) for r in results], err_msg=name
            )
            assert not getattr(dataset, name).flags.writeable
        for i, original in enumerate(results):
            assert_same_result(original, dataset.result(i))
            table, expected = dataset.reflections(i), original.reflections
            assert list(table.columns) == list(expected.columns)
            for column in expected.columns:
                np.testing.assert_array_equal(table[column], expected[column])
        assert_same_result(results[-1], dataset.result(-1))
        with pytest.raises(IndexError):
            dataset.result(9)
        dataset.validate_strict()
    with h5py.File(written.path) as source_file:
        assert source_file.attrs["version"] == 2 and source_file.attrs["count"] == 9
        offsets = source_file["results/reflection_offsets"][...]
        assert offsets.tolist() == np.cumsum([0] + [2, 15, 0] * 3).tolist()
        assert source_file["reflections/kept"].dtype == np.uint8
        assert source_file["reflections/hkl"].dtype == np.dtype("<i2")
        assert source_file["results/pattern_index"].dtype == np.dtype("<i2")
        assert source_file["results/sample_positions"].attrs["units"] == "um"
        assert source_file["results/cell_parameters"].attrs["component_units"].tolist() == [
            "nm", "nm", "nm", "deg", "deg", "deg"
        ]
        assert "units" not in source_file["results/tensor_beamline"].attrs
        assert source_file["results/reciprocal"].attrs["includes_two_pi"]
        assert "converged=0" in source_file["results/status"].attrs["description"]
        assert source_file["results/principal_strains"].attrs["columns"].tolist() == [
            "min", "mid", "max"
        ]
        assert source_file["results/tensor_beamline"].chunks is None
        assert source_file["fit"].attrs["cutoff_policy"] == "one_pass_initial_angular_residual"


def test_stored_frames_keep_nonsymmetric_matrices_in_row_order(tmp_path):
    written, _, _ = scan(tmp_path, patterns=(1,))
    with StrainDataset.open(written.path) as dataset:
        for i, result in enumerate(written.results):
            rotation = dataset.rotation[i]
            assert not np.allclose(rotation, rotation.T)
            np.testing.assert_array_equal(rotation, result.rotation)
            np.testing.assert_array_equal(dataset.reciprocal[i], result.reciprocal)
            crystal = dataset.tensors("crystal")[i]
            beamline = dataset.tensors("beamline")[i]
            assert np.count_nonzero(np.abs(crystal - np.diag(np.diag(crystal))) > 1e-5) == 6
            np.testing.assert_array_equal(crystal, result.tensor_in("crystal"))
            np.testing.assert_array_equal(beamline, result.tensor)
            np.testing.assert_allclose(rotation @ crystal @ rotation.T, beamline, atol=1e-10)
            assert not np.allclose(crystal, beamline, atol=1e-6)
        # Source pattern rows, not ordinals within the selection.
        assert dataset.source_pattern_row.tolist() == [1, 4, 7]
        assert dataset.pattern_index.tolist() == [1, 1, 1]


@pytest.mark.parametrize("coordinates", ["sample", "xhf", "crystal"])
def test_requested_frame_is_stored_when_not_beamline_or_crystal(tmp_path, coordinates):
    written, _, _ = scan(
        tmp_path, refiner_options={"coordinates": coordinates}, patterns=(1,)
    )
    with h5py.File(written.path) as source:
        assert ("tensor_requested" in source["results"]) == (coordinates != "crystal")
        if coordinates != "crystal":
            assert source["results/tensor_requested"].attrs["coordinates"] == coordinates
    with StrainDataset.open(written.path) as dataset:
        np.testing.assert_array_equal(
            dataset.tensors(coordinates), [r.tensor for r in written.results]
        )
        for other in ("sample", "xhf"):
            np.testing.assert_allclose(
                dataset.tensors(other),
                [r.tensor_in(other) for r in written.results],
                atol=1e-17,
            )
    for original, loaded in zip(written.results, load_strain_results(written.path)):
        assert_same_result(original, loaded)


def test_integer_frame_ids_and_depth_override(tmp_path):
    path, geometry, crystal, _ = indexing_file(tmp_path, frame_ids=(7, 8, 9))
    refiner = StrainRefiner(crystal, geometry=geometry)
    result = refiner.refine(path, frame_id=8, pattern=1, depth=5.0)
    assert result.measurements.provenance["depth_um"] == 5.0
    target = save_strain_results(result, tmp_path / "strain.h5", version=2)
    with StrainDataset.open(target) as dataset:
        assert dataset.frame_id.dtype == np.dtype("<i4")
        assert dataset.frame_id.tolist() == [8]
        # The depths column is the parent's stored depth; the override is provenance.
        assert dataset.depths.tolist() == [40.0]
        assert dataset.geometry_xml is not None
    (loaded,) = load_strain_results(target)
    assert loaded.frame_id == 8 and isinstance(loaded.frame_id, int)
    assert loaded.measurements.provenance["depth_um"] == 5.0
    assert_same_result(result, loaded)


def test_failed_refit_round_trips_with_its_cutoff_evidence(tmp_path):
    written, _, _ = scan(
        tmp_path,
        refiner_options={"max_residual_deg": 0.05, "condition_limit": 22},
        patterns=(1,),
    )
    for result in written.results:
        assert result.status == "ill_conditioned"
        assert result.provenance["initial_fit"]["status"] == "converged"
        assert not result.kept[-1] and np.isfinite(result.predicted_qhat).all()
    with StrainDataset.open(written.path) as dataset:
        assert dataset.n_reflections_kept.tolist() == [14] * 3
        assert np.isnan(dataset.principal_strains).all()
    for original, loaded in zip(written.results, load_strain_results(written.path)):
        assert_same_result(original, loaded)


def test_provenance_factoring_keeps_unknown_keys_and_geometry_presence(tmp_path):
    written, _, _ = scan(tmp_path, patterns=(1,))
    with h5py.File(written.path) as source:
        xml = source["source/geometry_xml"].asstr()[()]
        common = json.loads(source["provenance/measurement_common_json"].asstr()[()])
        assert "geometry_xml" not in common and "source" in common
        rows = [json.loads(text) for text in source["provenance/measurement_row_json"].asstr()[...]]
        # Every remaining key is shared, per file or per frame, or in a column.
        assert rows == [{}] * 3
        frames = source["provenance/frame_selection_json"].asstr()[...]
        assert [json.loads(text) for text in frames] == [
            {"frame_pattern_rows": [3 * i, 3 * i + 3]} for i in range(3)
        ]
    assert xml == written.results[0].measurements.provenance["geometry_xml"]

    def edit(result, measurement=None, fit=None):
        data = result.measurements
        if measurement is not None:
            data = replace(data, provenance_json=json.dumps(measurement(data.provenance)))
        provenance = result.provenance if fit is None else fit(result.provenance)
        return replace(result, measurements=data, provenance_json=json.dumps(provenance))

    def null_geometry(value):
        return {**value, "geometry_xml": None}

    def note(value):
        return {**value, "operator_note": {"text": "row", "values": [1, 2.5, None]}}

    variants = {
        "null": [edit(r, null_geometry, note) for r in written.results],
        "missing": [
            edit(r, (lambda v: {k: x for k, x in v.items() if k != "geometry_xml"}) if i == 1 else note)
            for i, r in enumerate(written.results)
        ],
    }
    for name, values in variants.items():
        target = save_strain_results(values, tmp_path / f"{name}.h5", version=2)
        with h5py.File(target) as source:
            # Null is not text, so it stays in the shared JSON.
            assert ("geometry_xml" in source["source"]) == (name == "missing")
        for original, loaded in zip(values, load_strain_results(target)):
            assert loaded.measurements.provenance == original.measurements.provenance
            assert loaded.provenance == original.provenance
    loaded = load_strain_results(tmp_path / "missing.h5")
    assert "geometry_xml" not in loaded[1].measurements.provenance
    assert loaded[0].measurements.provenance["geometry_xml"] == xml
    assert load_strain_results(tmp_path / "null.h5")[2].measurements.provenance["geometry_xml"] is None
    numbers = [1, 1.0, -0.0]
    typed = [
        edit(r, fit=lambda v, x=x: {**v, "count": x, "zero": 0.0 if x != -0.0 else -0.0})
        for r, x in zip(written.results, numbers)
    ]
    target = save_strain_results(typed, tmp_path / "typed.h5", version=2)
    loaded = [r.provenance for r in load_strain_results(target)]
    assert [type(p["count"]) for p in loaded] == [int, float, float]
    assert [np.copysign(1, p["zero"]) for p in loaded] == [1, 1, -1]
    reserved = edit(written.results[0], lambda v: {**v, "$absent": []})
    with pytest.raises(InputError, match="reserved"):
        save_strain_results(reserved, tmp_path / "reserved.h5", version=2)


def test_keys_missing_from_a_few_rows_are_still_stored_once(tmp_path):
    written, _, _ = scan(tmp_path)
    invalid = [i for i, r in enumerate(written.results) if r.status == "invalid_input"]
    assert invalid and "geometry_xml" not in written.results[invalid[0]].measurements.provenance
    with h5py.File(written.path) as source:
        assert "geometry_xml" in source["source"]
        common = json.loads(source["provenance/measurement_common_json"].asstr()[()])
        assert "detector_calibration" in common
        rows = source["provenance/measurement_row_json"].asstr()[...]
        for i, text in enumerate(rows):
            absent = json.loads(text).get("$absent", [])
            assert ("geometry_xml" in absent) == (i in invalid)
    for original, loaded in zip(written.results, load_strain_results(written.path)):
        assert loaded.measurements.provenance == original.measurements.provenance


def test_version_two_refuses_results_it_cannot_describe(tmp_path):
    written, refiner, source = scan(tmp_path, patterns=(1,))
    other = StrainRefiner(refiner.reference, fit="110000").refine_scan(source, patterns=(1,))
    with pytest.raises(InputError, match="one source with one configuration"):
        save_strain_results(written.results + other.results, tmp_path / "mixed.h5", version=2)
    ref, _, initial, q, _ = case()
    direct = refine_deviatoric(q, HKL, reference=ref, initial_reciprocal=initial)
    with pytest.raises(InputError, match="indexing-results"):
        save_strain_results(direct, tmp_path / "direct.h5", version=2)
    with pytest.raises(InputError, match="refine_scan"):
        save_strain_results([], tmp_path / "empty.h5", version=2)
    with pytest.raises(InputError, match="version"):
        save_strain_results(direct, tmp_path / "three.h5", version=3)
    sparse = StrainRefiner(refiner.reference).refine_scan(source, patterns=(0,)).results[0]
    data = sparse.measurements
    for hkl, peaks, field in (
        ([[40000, 1, 1], [1, 2, 3]], data.peak_indices, "hkl"),
        (data.hkl, [0, 2**40], "peak_index"),
    ):
        wide = replace(sparse, measurements=replace(data, hkl=hkl, peak_indices=np.array(peaks)))
        with pytest.raises(InputError, match=field):
            save_strain_results(wide, tmp_path / "wide.h5", version=2)
    assert not list(tmp_path.glob("*.partial"))
    assert not (tmp_path / "wide.h5").exists()


def test_version_two_destination_protections(tmp_path):
    written, _, source = scan(tmp_path, patterns=(1,))
    with pytest.raises(FileExistsError):
        save_strain_results(written.results, written.path, version=2)
    save_strain_results(written.results, written.path, version=2, overwrite=True)
    with pytest.raises(InputError, match="separate destination"):
        save_strain_results(written.results, source, version=2, overwrite=True)
    assert len(load_strain_results(written.path)) == 3


DAMAGE = {
    "version": lambda f: f.attrs.__setitem__("version", 999),
    "coordinates": lambda f: f.attrs.__setitem__("result_coordinates", "lab"),
    "offsets": lambda f: f["results/reflection_offsets"].__setitem__(1, 3),
    "kept": lambda f: f["reflections/kept"].__setitem__(3, 0),
    "kept_value": lambda f: f["reflections/kept"].__setitem__(0, 2),
    "status": lambda f: f["results/status"].__setitem__(0, 9),
    "duplicate_row": lambda f: f["results/source_pattern_row"].__setitem__(1, 0),
    "units": lambda f: f["results/depths"].attrs.__setitem__("units", "mm"),
    "success_nan": lambda f: f["results/tensor_crystal"].__setitem__(1, np.nan),
    "failure_value": lambda f: f["results/tensor_beamline"].__setitem__(0, 0.0),
    "missing_initial": lambda f: f["reflections"].__delitem__("initial_angular_residual_deg"),
    "cutoff_disabled": lambda f: f["fit"].attrs.__setitem__("max_residual_deg", np.nan),
    "n_parameters": lambda f: f["results/n_parameters"].__setitem__(1, 7),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_structural_damage_is_rejected_on_open(tmp_path, damage):
    written, _, _ = scan(tmp_path, refiner_options={"max_residual_deg": 0.05})
    with h5py.File(written.path, "r+") as target:
        DAMAGE[damage](target)
    with pytest.raises(InputError):
        StrainDataset.open(written.path)
    with pytest.raises(InputError):
        load_strain_results(written.path)


@pytest.mark.parametrize("damage", ["tensor", "provenance", "reflection"])
def test_numerical_damage_is_rejected_by_strict_validation(tmp_path, damage):
    written, _, _ = scan(tmp_path)
    with h5py.File(written.path, "r+") as target:
        if damage == "tensor":
            target["results/tensor_beamline"][1, 0, 0] += 1e-3
        elif damage == "provenance":
            target["provenance/fit_row_json"][1] = "[]"
        else:
            target["reflections/predicted_qhat"][3] = [1, 0, 0]
    with StrainDataset.open(written.path) as dataset:
        with pytest.raises(InputError):
            dataset.validate_strict()
        with pytest.raises(InputError):
            dataset.result(1)
    with pytest.raises(InputError):
        load_strain_results(written.path)


def test_csv_exports_cutoff_and_principal_columns(tmp_path):
    written, _, _ = scan(tmp_path, refiner_options={"max_residual_deg": 0.05}, patterns=(1,))
    summary, reflections = export_strain_csv(
        written.results, tmp_path / "catalogue.csv", tmp_path / "reflections.csv"
    )
    with summary.open() as handle:
        catalogue = list(csv.DictReader(handle))
    with reflections.open() as handle:
        spots = list(csv.DictReader(handle))
    first = written.results[0]
    row = catalogue[0]
    assert float(row["principal_strain_min"]) == first.principal_strains[0]
    assert float(row["principal_strain_max"]) == first.principal_strains[2]
    assert float(row["max_shear_strain"]) == first.max_shear_strain
    assert float(row["rms_kept_error_deg"]) == first.rms_kept_error_deg
    assert row["n_reflections"] == row["n_reflections_input"] == "15"
    assert row["n_reflections_kept"] == "14" and row["trim_skipped"] == "0"
    assert [s["kept"] for s in spots[:15]] == ["1"] * 14 + ["0"]
    assert float(spots[14]["initial_angular_residual_deg"]) == (
        first.initial_angular_residual_deg[14]
    )


def _add(name, index, delta):
    def damage(f):
        values = f[name][index]
        f[name][index] = values + delta

    return damage


def _set(name, index, value):
    return lambda f: f[name].__setitem__(index, value)


def _roll_kept(f):
    # Result 1 has reflections 2 to 16; the count of kept reflections stays.
    f["reflections/kept"][2:17] = np.roll(f["reflections/kept"][2:17], 1)


# Finite values of the right dtype and shape that disagree with the rest of
# the file, and the earliest stage that detects them ("open", "row", "strict").
VALUE_DAMAGE = {
    "principal_strains": (_set("results/principal_strains", 1, [7.0, 8.0, 9.0]), "row"),
    "source_pattern_row": (_set("results/source_pattern_row", 1, 999999999), "row"),
    "von_mises_strain": (_add("results/von_mises_strain", 1, 1e-4), "row"),
    "tensor_crystal": (_add("results/tensor_crystal", 1, np.diag([1e-6, -1e-6, 0])), "row"),
    "tensor_crystal_shear": (
        _add("results/tensor_crystal", 1, 1e-9 * np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])),
        "row",
    ),
    "rms_error_deg": (_add("results/rms_error_deg", 1, 1e-3), "row"),
    "rms_kept_error_deg": (_add("results/rms_kept_error_deg", 1, 1e-3), "row"),
    "predicted_energy_kev": (_add("reflections/predicted_energy_kev", 3, 0.01), "row"),
    "pattern_index": (_set("results/pattern_index", 1, 9), "row"),
    "frame_index": (_set("results/frame_index", 1, 1), "open"),
    "kept": (_roll_kept, "row"),
    "frame_id": (_set("results/frame_id", 1, "p-2"), "strict"),
    "sample_position": (_set("results/sample_positions", 1, [1.0, 2.0, 3.0]), "strict"),
    "depth": (_add("results/depths", 1, 1.0), "strict"),
}


@pytest.mark.parametrize("damage", VALUE_DAMAGE)
def test_redundant_values_that_disagree_are_rejected(tmp_path, damage):
    written, _, _ = scan(tmp_path, refiner_options={"max_residual_deg": 0.05})
    change, stage = VALUE_DAMAGE[damage]
    with h5py.File(written.path, "r+") as target:
        change(target)
    if stage == "open":
        with pytest.raises(InputError):
            StrainDataset.open(written.path)
    else:
        with StrainDataset.open(written.path) as dataset:
            dataset.result(0)
            if stage == "row":
                with pytest.raises(InputError):
                    dataset.result(1)
            with pytest.raises(InputError):
                dataset.validate_strict()
    with pytest.raises(InputError):
        load_strain_results(written.path)


SETTING_DAMAGE = {
    "max_nfev": lambda f: f["fit"].attrs.__setitem__("max_nfev", 999),
    "condition_limit": lambda f: f["fit"].attrs.__setitem__("condition_limit", 1e9),
    "min_reflections": lambda f: f["fit"].attrs.__setitem__("min_reflections", 3),
    "sha256": lambda f: f["source"].attrs.__setitem__("indexing_sha256", "0" * 64),
    "indexing_path": lambda f: f["source"].attrs.__setitem__("indexing_path", "/elsewhere.h5"),
    "crystal_name": lambda f: f["source"].attrs.__setitem__("crystal_name", "other"),
    "reference_cell": _add("source/reference_cell", 0, 1e-6),
    "result_coordinates": lambda f: f.attrs.__setitem__("result_coordinates", "sample"),
}


@pytest.mark.parametrize("damage", SETTING_DAMAGE)
def test_shared_settings_must_agree_with_every_fit(tmp_path, damage):
    written, _, _ = scan(tmp_path, patterns=(1,))
    with h5py.File(written.path, "r+") as target:
        if damage == "result_coordinates":
            target["results"]["tensor_requested"] = target["results/tensor_beamline"][...]
            for key, value in target["results/tensor_beamline"].attrs.items():
                target["results/tensor_requested"].attrs[key] = value
        SETTING_DAMAGE[damage](target)
    with pytest.raises(InputError):
        StrainDataset.open(written.path)
    with pytest.raises(InputError):
        load_strain_results(written.path)


ROW_DAMAGE = {
    "absent_and_set": ("measurement_row_json", 0, {"$absent": ["detector_id"], "detector_id": "x"}),
    "absent_unknown": ("measurement_row_json", 0, {"$absent": ["operator"]}),
    "absent_repeated": ("measurement_row_json", 0, {"$absent": ["detector_id", "detector_id"]}),
    "selection_absent_and_set": (
        "measurement_row_json",
        0,
        {"selection": {"$absent": ["frame_index"], "frame_index": 0}},
    ),
    "typed_twice": ("fit_row_json", 0, {"optimality": 1.0}),
    "typed_absent": ("fit_row_json", 0, {"$absent": ["optimality"]}),
    "frame_absent_unknown": ("frame_selection_json", 0, {"$absent": ["operator"]}),
    "not_an_object": ("fit_row_json", 0, []),
}


@pytest.mark.parametrize("damage", ROW_DAMAGE)
def test_contradictory_provenance_rows_are_rejected(tmp_path, damage):
    written, _, _ = scan(tmp_path, patterns=(1,))
    name, row, value = ROW_DAMAGE[damage]
    with h5py.File(written.path, "r+") as target:
        target[f"provenance/{name}"][row] = json.dumps(value)
    with StrainDataset.open(written.path) as dataset:
        with pytest.raises(InputError):
            dataset.result(0)


def test_duplicate_frame_pattern_is_rejected(tmp_path):
    # Two distinct parent rows claiming the same (frame_index, pattern_index)
    # via a row-level frame_pattern_rows override (rejected on open, strict read, and write).
    dup_dir = tmp_path / "dup"
    dup_dir.mkdir()
    written, _, _ = scan(dup_dir, patterns="all")
    with h5py.File(written.path, "r+") as target:
        target["results/pattern_index"][1] = 0
        row_json = json.loads(target["provenance/measurement_row_json"].asstr()[1])
        row_json.setdefault("selection", {})["frame_pattern_rows"] = [1, 3]
        target["provenance/measurement_row_json"][1] = json.dumps(row_json, sort_keys=True)
    with pytest.raises(InputError, match="frame_index, pattern_index"):
        StrainDataset.open(written.path)
    with pytest.raises(InputError):
        load_strain_results(written.path)

    # Same contradiction rejected on write.
    r0, r1 = written.results[0], written.results[1]
    m1 = r1.measurements.provenance
    m1["selection"]["frame_pattern_rows"] = [1, 3]
    bad_r1 = replace(
        r1,
        measurements=replace(
            r1.measurements, pattern_index=0, provenance_json=json.dumps(m1)
        ),
    )
    with pytest.raises(InputError):
        save_strain_results([r0, bad_r1], dup_dir / "bad_dup.h5", version=2)


def test_selection_absent_depth_with_nan_depth_is_rejected(tmp_path):
    written, _, _ = scan(tmp_path, patterns=(1,))
    # Set stored depth to NaN (which matches JSON null) and mark "depth" absent.
    with h5py.File(written.path, "r+") as target:
        target["results/depths"][0] = np.nan
        row0 = json.loads(target["provenance/measurement_row_json"].asstr()[0])
        row0.setdefault("selection", {})["$absent"] = ["depth"]
        target["provenance/measurement_row_json"][0] = json.dumps(row0, sort_keys=True)
    with StrainDataset.open(written.path) as dataset:
        with pytest.raises(InputError):
            dataset.result(0)
        with pytest.raises(InputError):
            dataset.validate_strict()
    with pytest.raises(InputError):
        load_strain_results(written.path)


def test_values_that_differ_from_defaults_and_columns_round_trip(tmp_path):
    written, refiner, source = scan(tmp_path, patterns=(1,))

    def edit(result, i):
        data = result.measurements
        measurement = data.provenance
        fit = result.provenance
        if i == 1:
            # Keys that a column or a default also gives, with other values.
            measurement["centroid_sha256"] = "user"
            measurement["depth_um"] = 7.5
            measurement["detector_index"] = 2.0
            measurement["selection"]["source_peak_indices"] = [9, 8]
            measurement["selection"]["note"] = {"text": "row", "values": [1, 2.5, None]}
            del measurement["selection"]["group"]
            fit["optimality"] = 1
            fit["effective_initial_rotation"] = None
            fit["initial_reciprocal"] = "custom"
            fit["operator"] = "b"
        else:
            fit["operator"] = "a"
        data = replace(data, provenance_json=json.dumps(measurement))
        return replace(result, measurements=data, provenance_json=json.dumps(fit))

    values = [edit(r, i) for i, r in enumerate(written.results)]
    target = save_strain_results(values, tmp_path / "edited.h5", version=2)
    for original, loaded in zip(values, load_strain_results(target)):
        assert loaded.measurements.provenance == original.measurements.provenance
        assert loaded.provenance == original.provenance
    with h5py.File(target) as file:
        measurement = json.loads(file["provenance/measurement_row_json"].asstr()[1])
        fit = json.loads(file["provenance/fit_row_json"].asstr()[1])
        common = json.loads(file["provenance/fit_common_json"].asstr()[()])
        rotation = file["provenance/effective_initial_rotation"][...]
        frame = json.loads(file["provenance/frame_selection_json"].asstr()[1])
    assert measurement["centroid_sha256"] == "user" and measurement["depth_um"] == 7.5
    # The only fit of its frame lacks a key that the other frames share.
    assert frame["$absent"] == ["group"]
    assert fit["operator"] == "b" and common["operator"] == "a"
    assert fit["effective_initial_rotation"] is None and np.isnan(rotation[1]).all()
    assert np.isfinite(rotation[[0, 2]]).all()
    assert type(load_strain_results(target)[1].measurements.provenance["detector_index"]) is float


def test_subset_peak_identities_are_kept_and_repeated_metadata_stored_once(tmp_path):
    path, geometry, crystal, _ = indexing_file(tmp_path)
    refiner = StrainRefiner(crystal, geometry=geometry)
    first = refiner.refine(path, frame_id="p-0", pattern=1)
    full = refiner.refine(path, frame_id="p-1", pattern=1)
    subset = refiner.refine(
        path, frame_id="p-1", pattern=1, peak_indices=full.measurements.peak_indices[2:]
    )
    target = save_strain_results([first, subset], tmp_path / "subset.h5", version=2)
    (_, loaded) = load_strain_results(target)
    assert loaded.measurements.provenance == subset.measurements.provenance
    with h5py.File(target) as file:
        rows = [json.loads(t) for t in file["provenance/measurement_row_json"].asstr()[...]]
        frames = file["provenance/frame_selection_json"].asstr()[...]
        assert file["provenance/frame_index"][...].tolist() == [0, 1]
        assert "more than half" in file["provenance/fit_common_json"].attrs["description"]
    assert rows[0] == {}
    assert rows[1] == {
        "selection": {"source_peak_indices": full.measurements.peak_indices.tolist()}
    }
    assert [json.loads(text) for text in frames] == [
        {"frame_pattern_rows": [0, 3]},
        {"frame_pattern_rows": [3, 6]},
    ]
