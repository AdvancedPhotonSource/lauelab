# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Energy-scan reduction: accumulation, grouping, grid and inputs; no Igor-runtime goldens."""

import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from conftest import requires_liblaue
from lauelab.energy import QScan, load_q_scan, q_distribution, q_scan, save_q_scan
from lauelab.energy import _scan
from lauelab.indexing import InputError, ScanFrame, load_mask
from lauelab.reconstruct import ScanReader, prepare_scan, reconstruct_scan
from tests.data.energy.generate import CALIBRATION, GRID, ROI, geometry_xml, write_image
from tests.data.energy.reference import q_at, round_away
from tests.data.reconstruction.generate_reference import DEPTH_RANGE_UM, GEOMETRY_FILE, write_input_file

pytestmark = requires_liblaue
DATA = Path(__file__).parent/"data/energy"
LAMBDA_1NM = 1.239841857  # keV for a 1 nm wavelength
FIELDS = ("q_nm_inv", "intensity_mean", "intensity_sum", "pixel_count", "nonfinite_pixel_count")


@pytest.fixture
def flat_geometry(tmp_path):
    calibration = {"pixels": [3, 3], "size_um": [300000., 300000.],
                   "translation_um": [0., 0., 100000.], "rotation_vector_rad": [0., 0., 0.]}
    path = tmp_path/"flat.xml"
    path.write_text(geometry_xml(calibration, slot=0))
    return path


def flat_q(energy):
    """Closed-form Q of the 3x3 flat detector (pitch = distance) in image[y, x] order."""
    axial = 4*math.pi*math.sin(math.atan(1)/2)
    corner = 4*math.pi*math.sin(math.atan(math.sqrt(2))/2)
    unit = np.array([[corner, axial, corner], [axial, 0, axial], [corner, axial, corner]])
    return unit*energy/LAMBDA_1NM


def scan(images, geometry, metadata, **changes):
    options = dict(geometry=geometry, metadata=metadata, monochromatic=True, normalization="none",
                   q_first=0., q_last=12., q_points=13)
    return q_scan(images, **(options | changes))


def at(energy, x=0., y=0., z=0., **extra):
    return {"energy_kev": energy, "sample_position": (x, y, z), **extra}


def test_one_frame_scan_reproduces_q_distribution_exactly_on_a_shared_grid():
    options = dict(geometry=DATA/"geometry.xml", mask=load_mask(DATA/"mask.h5"), dark=DATA/"dark.h5",
                   roi=ROI, q_first=GRID[0], q_last=GRID[1], q_points=GRID[2])
    single = q_distribution(DATA/"rings.h5", **options)
    result = q_scan([DATA/"rings.h5"], **options)
    assert result.intensity_mean.shape == (1, GRID[2])
    for name in FIELDS[1:]:
        np.testing.assert_array_equal(getattr(result, name)[0], getattr(single, name))
    np.testing.assert_array_equal(result.q_nm_inv, single.q_nm_inv)
    assert result.frame_normalization_factor[0] == single.provenance["normalization"]["factor"] == 5
    assert result.frame_pixel_count[0] == single.pixel_count.sum()
    assert result.provenance["frames"][0]["source"]["sha256"] == single.provenance["source"]["sha256"]
    assert result.intensity_units == single.intensity_units
    assert result.intensity_label == single.intensity_label


def test_one_frame_scan_keeps_a_pixel_on_a_block_boundary(tmp_path):
    calibration = {"pixels": [300, 300], "size_um": [60000., 60000.],
                   "translation_um": [0., 0., 50000.], "rotation_vector_rad": [0., 0., 0.]}
    geometry = tmp_path/"g.xml"
    geometry.write_text(geometry_xml(calibration, slot=0))
    mask = np.zeros((300, 300), np.uint8)
    mask.reshape(-1)[65537:] = 1  # the last unmasked ROI index is 65536, the start of the second block
    options = dict(geometry=geometry, metadata={"energy_kev": 12.0}, monochromatic=True, normalization="none",
                   mask=mask, q_first=0., q_last=60., q_points=601)
    single = q_distribution(np.ones((300, 300)), **options)
    result = q_scan([np.ones((300, 300))], **options)
    assert single.pixel_count.sum() == result.frame_pixel_count[0] == 65537
    np.testing.assert_array_equal(result.pixel_count[0], single.pixel_count)


def test_positions_pool_normalized_sums_over_total_occupancy(flat_geometry):
    # Unequal energies, occupancies, masks-by-grid and normalization factors in
    # one position: the mean is sum(F*J) / pixel samples, not a mean of means.
    images = [np.full((3, 3), 2.), np.full((3, 3), 3.)]
    images[1][0, 0] = 30.
    metadata = [at(LAMBDA_1NM, exposure_seconds=2.), at(2*LAMBDA_1NM, exposure_seconds=4.)]
    result = scan(images, flat_geometry, metadata, normalization="exposure")
    sums, counts = np.zeros(13), np.zeros(13, dtype=np.int64)
    for image, energy, factor in zip(images, (LAMBDA_1NM, 2*LAMBDA_1NM), (0.5, 0.25)):
        for value, q in zip(image.ravel(), flat_q(energy).ravel()):
            index = math.floor(q+0.5)
            if index < 13:
                sums[index] += value*factor
                counts[index] += 1
    np.testing.assert_array_equal(result.pixel_count[0], counts)
    np.testing.assert_allclose(result.intensity_sum[0], sums, rtol=1e-15)
    occupied = counts > 0
    np.testing.assert_allclose(result.intensity_mean[0][occupied], sums[occupied]/counts[occupied], rtol=1e-15)
    assert np.isnan(result.intensity_mean[0][~occupied]).all()
    np.testing.assert_array_equal(result.frame_normalization_factor, [0.5, 0.25])
    np.testing.assert_array_equal(result.frame_energy_kev, [LAMBDA_1NM, 2*LAMBDA_1NM])
    np.testing.assert_array_equal(result.frame_count, [2])
    # Corner pixels of the second frame (Q 11.55) are inside, axial pixels (Q 9.96) too.
    assert result.frame_pixel_count.tolist() == [9, 9]


def test_all_zero_frames_are_measurements_and_are_reported(flat_geometry):
    images = [np.full((3, 3), 4.), np.zeros((3, 3))]
    metadata = [at(LAMBDA_1NM), at(LAMBDA_1NM)]
    result = scan(images, flat_geometry, metadata)
    # Igor skips an all-zero frame, which would leave the mean at 4.
    occupied = result.pixel_count[0] > 0
    assert (result.intensity_mean[0][occupied] == 2).all()
    assert result.provenance["diagnostics"]["all_zero_frames"] == [1]
    # Frames are processed in order of depth; diagnostics list them in input order.
    images = [np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3))]
    result = scan(images, flat_geometry, [at(LAMBDA_1NM)]*3, depth=[500., 0., 0.], group_by=())
    assert result.provenance["diagnostics"]["all_zero_frames"] == [0, 2]


def test_frames_outside_an_explicit_window_are_allowed_and_reported(flat_geometry):
    images = [np.ones((3, 3)), np.ones((3, 3))]
    result = scan(images, flat_geometry, [at(LAMBDA_1NM), at(10*LAMBDA_1NM)])
    assert result.frame_pixel_count.tolist() == [9, 1]  # only the Q = 0 pixel of the second frame
    result = scan(images, flat_geometry, [at(LAMBDA_1NM), at(30*LAMBDA_1NM)], q_first=4., q_last=7., q_points=4)
    assert result.frame_pixel_count.tolist() == [8, 0]
    assert result.provenance["diagnostics"]["frames_outside_grid"] == [1]
    with pytest.raises(InputError, match="no selected pixels"):
        scan(images, flat_geometry, [at(30*LAMBDA_1NM), at(30*LAMBDA_1NM)], q_first=4., q_last=7., q_points=4)


def test_coordinates_group_frames_in_order_of_first_frame(flat_geometry):
    images = [np.ones((3, 3))]*5
    metadata = [at(1.0, x=5.0), at(1.0, x=0.0), at(1.1, x=5.04), at(1.1, x=0.03), at(1.2, x=5.0, y=1.0)]
    result = scan(images, flat_geometry, metadata)
    assert result.frame_position_index.tolist() == [0, 1, 0, 1, 2]
    np.testing.assert_array_equal(result.frame_count, [2, 2, 1])
    np.testing.assert_allclose(result.sample_position_um, [[5.02, 0, 0], [0.015, 0, 0], [5, 1, 0]])
    assert np.isnan(result.depth_um).all()  # no frame records a depth
    np.testing.assert_array_equal(result.frame_depth_um, 0)  # but Q uses zero
    np.testing.assert_allclose(result.frame_sample_position_um[2], [5.04, 0, 0])
    pooled = scan(images, flat_geometry, metadata, group_by=("y",))
    assert pooled.frame_position_index.tolist() == [0, 0, 0, 0, 1]
    # x varies within the pooled position: its coordinate is not a measured location.
    assert np.isnan(pooled.sample_position_um[0, 0]) and pooled.sample_position_um[0, 1] == 0
    everything = scan(images, flat_geometry, metadata, group_by=())
    assert everything.frame_count.tolist() == [5]
    np.testing.assert_array_equal(everything.pixel_count[0], result.pixel_count.sum(axis=0))
    labelled = scan(images, flat_geometry, metadata, position_labels=["b", "a", "b", 7, "a"])
    assert labelled.frame_position_index.tolist() == [0, 1, 0, 2, 1]
    assert labelled.provenance["positions"]["labels"] == ["b", "a", "b", 7, "a"]


def test_grouping_refuses_ambiguous_coordinates(flat_geometry):
    images = [np.ones((3, 3))]*3
    with pytest.raises(InputError, match="chain of steps"):
        scan(images, flat_geometry, [at(1.0, x=0.0), at(1.0, x=0.08), at(1.0, x=0.16)])
    tighter = scan(images, flat_geometry, [at(1.0, x=0.0), at(1.0, x=0.08), at(1.0, x=0.16)],
                   position_tolerance_um=0.05)
    assert tighter.frame_count.tolist() == [1, 1, 1]
    with pytest.raises(InputError, match="recorded for some frames"):
        scan(images, flat_geometry, [at(1.0), at(1.0), {"energy_kev": 1.0}])
    with pytest.raises(InputError, match="no frame records any"):
        scan(images, flat_geometry, [{"energy_kev": 1.0}]*3)
    assert scan(images, flat_geometry, [{"energy_kev": 1.0}]*3, group_by=()).frame_count.tolist() == [3]
    with pytest.raises(InputError, match="either group_by or position_labels"):
        scan(images, flat_geometry, [at(1.0)]*3, group_by=(), position_labels=[1, 2, 3])
    for labels in ([1, 2], "abc", [1.5, 2, 3], [True, 2, 3]):
        with pytest.raises(InputError, match="position_labels"):
            scan(images, flat_geometry, [at(1.0)]*3, position_labels=labels)
    with pytest.raises(InputError, match="group_by"):
        scan(images, flat_geometry, [at(1.0)]*3, group_by=("x", "h"))


def test_per_frame_depth_moves_q_and_defines_positions(flat_geometry):
    images = [np.ones((3, 3))]*2
    metadata = [at(LAMBDA_1NM)]*2
    result = scan(images, flat_geometry, metadata, depth=[0., 50000.])
    assert result.frame_position_index.tolist() == [0, 1]
    np.testing.assert_array_equal(result.depth_um, [0., 50000.])
    # A sample 50 mm downstream halves the distance: axial pixels move to
    # 4*pi*sin(atan(2)/2) = 6.61 and corners to 4*pi*sin(atan(sqrt(8))/2) = 7.26 1/nm.
    assert round(4*math.pi*math.sin(math.atan(2)/2)) == round(4*math.pi*math.sin(math.atan(math.sqrt(8))/2)) == 7
    np.testing.assert_array_equal(np.flatnonzero(result.pixel_count[1]), [0, 7])
    assert result.pixel_count[1, 7] == 8
    with pytest.raises(InputError, match="depth has 3 items for 2 frames"):
        scan(images, flat_geometry, metadata, depth=[0., 1., 2.])


def test_frames_must_share_pixels_detector_units_and_dark(flat_geometry):
    with pytest.raises(InputError, match=r"frame 1 \(array\).*same stored shape"):
        scan([np.ones((3, 3)), np.ones((2, 3))], flat_geometry, [at(1.0)]*2, group_by=())
    with pytest.raises(InputError, match="frame 1.*intensity_units"):
        scan([np.ones((3, 3))]*2, flat_geometry, [at(1.0, intensity_units="counts"), at(1.0)], group_by=())
    with pytest.raises(InputError, match="frame 1.*exposure_seconds does not match"):
        scan([np.ones((3, 3))]*2, flat_geometry, [at(1.0, exposure_seconds=1.), at(1.0, exposure_seconds=2.)],
             dark=np.zeros((3, 3)), dark_metadata={"exposure_seconds": 1.}, group_by=())
    with pytest.raises(InputError, match="metadata has 1 items for 2 frames"):
        scan([np.ones((3, 3))]*2, flat_geometry, [at(1.0)])
    with pytest.raises(InputError, match="frame 0.*monochromatic"):
        scan([np.ones((3, 3))], flat_geometry, [at(1.0)], monochromatic=None)
    with pytest.raises(InputError, match="frame 0.*exposure_seconds"):
        scan([np.ones((3, 3))], flat_geometry, [at(1.0)], normalization="i0")
    with pytest.raises(InputError, match="ScanReader or a sequence"):
        scan(np.ones((3, 3)), flat_geometry, [at(1.0)])


def test_allocation_guard_counts_positions_times_centers(flat_geometry):
    images = [np.ones((3, 3))]*2
    metadata = [at(1.0, x=0.), at(1.0, x=1.)]
    assert scan(images, flat_geometry, metadata, max_bins=26).intensity_mean.shape == (2, 13)
    with pytest.raises(InputError, match="2 positions × 13 Q centers exceed max_bins=25"):
        scan(images, flat_geometry, metadata, max_bins=25)


@pytest.mark.parametrize("energies, expected", [
    ([10., 10.1, 10.2, 10.20005, 10.4], 0.1),    # jitter below 0.2 eV is ignored
    ([10., 10.1, 10., 10.1], 0.1),                # repeated sweeps
    ([10., 10.3, 10.1, 10.2], 0.1),               # acquisition order does not matter
    ([10., 10.0001], 0.0),                        # no step: no energy contribution
    ([12.], 0.0),
])
def test_energy_step_is_lower_median_gap_between_sorted_energies(energies, expected):
    assert _scan._energy_step(np.array(energies)) == pytest.approx(expected, abs=1e-12)


def test_energy_step_is_taken_within_each_position():
    sweep = 20.0 + 0.1*np.arange(10)
    # A second position measures the same sweep 0.4 eV higher: sorted together, the offsets
    # outnumber the steps of 0.1 keV.
    energies = np.concatenate([sweep, sweep+0.0004])
    assert _scan._energy_step(energies) == pytest.approx(0.0004)
    position = np.repeat([0, 1], 10)
    assert _scan._scan_energy_step(energies, position) == pytest.approx(0.1)
    # Positions of one frame have no step: the step of all frames is used.
    assert _scan._scan_energy_step(sweep, np.arange(10)) == pytest.approx(0.1)


def test_automatic_grid_matches_an_independent_scalar_calculation():
    energies = [11.9, 12.0, 12.1, 12.2]
    mask = load_mask(DATA/"mask.h5")
    result = q_scan([DATA/"rings.h5"]*4, geometry=DATA/"geometry.xml", mask=mask, dark=DATA/"dark.h5", roi=ROI,
                    metadata=[{"energy_kev": e} for e in energies], group_by=())
    y0, y1, x0, x1 = ROI
    q = [q_at(x, y, CALIBRATION, e) for e in energies for y in range(y0, y1) for x in range(x0, x1) if not mask[y, x]]
    mx, my = round_away((x0+x1-1)/2), round_away((y0+y1-1)/2)
    middle = q_at(mx, my, CALIBRATION, 12.2)
    estimate = 1.1*max(abs(q_at(mx+1, my, CALIBRATION, 12.2)-middle), abs(q_at(mx, my+1, CALIBRATION, 12.2)-middle),
                       middle*0.1/12.2)
    grid = result.provenance["grid"]
    assert grid["first_nm_inv"] == pytest.approx(min(q), rel=1e-12)
    assert grid["last_nm_inv"] == pytest.approx(max(q), rel=1e-12)
    assert grid["estimated_step_nm_inv"] == pytest.approx(estimate, rel=1e-9)
    assert grid["energy_step_kev"] == pytest.approx(0.1, abs=1e-12)
    assert grid["points"] == round_away((max(q)-min(q))/estimate)+1
    np.testing.assert_array_equal(result.q_nm_inv[[0, -1]], [grid["first_nm_inv"], grid["last_nm_inv"]])
    assert result.pixel_count.sum() == len(q)  # automatic endpoints keep every pixel


def test_hdf5_frames_record_identity_and_component_positions(tmp_path):
    paths = []
    for index, (energy, x) in enumerate(((12.0, 1.0), (12.1, 1.0))):
        path = tmp_path/f"e{index}.h5"
        write_image(path, np.full((80, 96), 3.))
        with h5py.File(path, "a") as target:
            target["entry1/sample/incident_energy"][...] = energy
            target.create_dataset("entry1/sample/sampleX", data=[x])
            target.create_dataset("entry1/sample/sampleY", data=[2.0])  # no sampleZ
        paths.append(path)
    result = q_scan(paths, geometry=DATA/"geometry.xml", roi=ROI)
    np.testing.assert_array_equal(result.frame_sample_position_um, [[1, 2, np.nan]]*2)
    np.testing.assert_array_equal(result.frame_energy_kev, [12.0, 12.1])
    assert result.frame_count.tolist() == [1+1]
    sources = [frame["source"] for frame in result.provenance["frames"]]
    assert [source["path"] for source in sources] == [str(path.resolve()) for path in paths]
    assert all(len(source["sha256"]) == 64 for source in sources)
    assert result.provenance["input"] == {"kind": "sequence"}


@pytest.fixture(scope="module")
def energy_wire_scan(tmp_path_factory):
    """Two reconstructed points of one sample position at two energies."""
    directory = tmp_path_factory.mktemp("energy-wire")
    paths = []
    for index, energy in enumerate((19.9, 20.1)):
        path = directory/f"e{index}.h5"
        write_input_file(path)
        with h5py.File(path, "a") as source:
            source["entry1/sample/incident_energy"][...] = energy
            for name, value in {"entry1/microDiffraction/MonoMode": "monochromatic",
                                "entry1/detector/exposure": [2.]}.items():
                if name in source:
                    del source[name]
                source.create_dataset(name, data=value)
        paths.append(path)
    result = reconstruct_scan(paths, directory/"scan", geometry=GEOMETRY_FILE, detector=0,
                              depth_range=DEPTH_RANGE_UM, threads_per_worker=1)
    assert result.complete
    return directory/"scan"/"scan.h5"


def test_scan_reader_input_expands_points_then_depths(energy_wire_scan):
    with ScanReader(energy_wire_scan) as reader:
        entries = reader.points
        frames = [ScanFrame(reader.point_path(e.point_id), e.point_id, d) for e in entries for d in range(e.shape[0])]
        result = q_scan(reader, geometry=GEOMETRY_FILE, normalization="exposure", q_first=100., q_last=170.,
                        q_points=701)
    n_depths = entries[0].shape[0]
    assert len(result.frame_position_index) == 2*n_depths
    # One sample position: positions are the depths, each with both energies.
    assert result.frame_count.tolist() == [2]*n_depths
    np.testing.assert_array_equal(result.frame_position_index, np.tile(np.arange(n_depths), 2))
    np.testing.assert_array_equal(result.frame_energy_kev, [19.9]*n_depths+[20.1]*n_depths)
    np.testing.assert_array_equal(result.frame_normalization_factor, 0.5)
    assert result.provenance["input"]["kind"] == "scan"
    assert len(result.provenance["prior_processing"]) == 2
    # Point metadata, with its monitor vectors, is recorded once per point, not per depth.
    assert len(result.provenance["point_metadata"]) == 2
    assert not any("file_metadata" in record for record in result.provenance["frames"])
    explicit = q_scan(frames, geometry=GEOMETRY_FILE, normalization="exposure", q_first=100., q_last=170.,
                      q_points=701)
    for name in FIELDS:
        np.testing.assert_array_equal(getattr(explicit, name), getattr(result, name))
    # Each position equals the sum of the per-frame profiles of its two energies.
    for depth in (0, n_depths//2):
        singles = [q_distribution(frames[depth+k*n_depths], geometry=GEOMETRY_FILE, normalization="exposure",
                                  q_first=100., q_last=170., q_points=701) for k in (0, 1)]
        np.testing.assert_array_equal(result.pixel_count[depth], sum(s.pixel_count for s in singles))
        np.testing.assert_allclose(result.intensity_sum[depth], sum(s.intensity_sum for s in singles), rtol=1e-14)
        assert result.depth_um[depth] == singles[0].provenance["selection"]["depth_um"]
    with pytest.raises(InputError, match=r"frame 0 \(e0.h5, point 'e0', depth index 0\): i0_counts"):
        q_scan(frames[:1], geometry=GEOMETRY_FILE)


def test_scan_reader_results_round_trip(energy_wire_scan, tmp_path):
    with ScanReader(energy_wire_scan) as reader:
        result = q_scan(reader, geometry=GEOMETRY_FILE, normalization="exposure", q_first=100., q_last=170.,
                        q_points=701)
    loaded = load_q_scan(save_q_scan(result, tmp_path/"scan-q.h5"))
    assert loaded.provenance == result.provenance
    np.testing.assert_array_equal(loaded.frame_position_index, result.frame_position_index)


def test_an_incomplete_scan_is_refused(tmp_path):
    raw = tmp_path/"p0.h5"
    write_input_file(raw)
    with prepare_scan([raw], tmp_path/"scan", geometry=GEOMETRY_FILE, detector=0, depth_range=DEPTH_RANGE_UM):
        pass
    with ScanReader(tmp_path/"scan"/"scan.h5") as reader, pytest.raises(InputError, match="is unattempted"):
        q_scan(reader, geometry=GEOMETRY_FILE)


def test_result_is_read_only_and_checks_frame_membership(flat_geometry):
    result = scan([np.ones((3, 3))]*2, flat_geometry, [at(1.0, x=0.), at(1.0, x=1.)])
    assert isinstance(result, QScan)
    with pytest.raises(ValueError):
        result.intensity_mean[0, 0] = 1
    values = {name: getattr(result, name) for name in (
        "q_nm_inv", "intensity_mean", "intensity_sum", "pixel_count", "nonfinite_pixel_count",
        "sample_position_um", "depth_um", "frame_count", "frame_position_index", "frame_energy_kev",
        "frame_depth_um", "frame_sample_position_um", "frame_normalization_factor", "frame_pixel_count")}
    with pytest.raises(InputError, match="frame_count"):
        QScan(**(values | {"frame_position_index": np.array([0, 0])}), provenance=result.provenance)
    with pytest.raises(InputError, match="occupancy"):
        QScan(**(values | {"frame_pixel_count": values["frame_pixel_count"]+1}), provenance=result.provenance)
    # The same total, divided differently between the positions.
    with pytest.raises(InputError, match="occupancy"):
        QScan(**(values | {"frame_pixel_count": values["frame_pixel_count"]+[-1, 1]}), provenance=result.provenance)
