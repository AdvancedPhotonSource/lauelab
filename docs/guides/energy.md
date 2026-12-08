# Reduce monochromatic images and energy scans to intensity versus Q

Use {func}`~lauelab.energy.q_distribution` to calculate mean intensity versus scattering-vector magnitude Q from one monochromatic detector image. Use {func}`~lauelab.energy.q_scan` to reduce the frames of an energy scan to one such profile per sample position, and {func}`~lauelab.energy.fit_q_peaks` to fit a peak to each profile and calculate lattice strain from a reference d-spacing. Results contain intensity sums, pixel counts, nonfinite-pixel counts, and processing settings. Q is in `1/nm`, including the factor of two pi.

You need each image's photon energy and calibrated detector geometry. The calculations run in Python without crystal indexing or an Igor installation. They do not construct reciprocal-space volumes.

## Run the synthetic example

The synthetic fixtures in `tests/data/energy/` contain an image with rings centered at 6.5 and 13 `1/nm`, a matching dark image, and an exclusion mask. Run this example from the repository root with the package installed:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from lauelab.energy import (
    q_distribution, save_q_distribution, load_q_distribution,
    export_q_distribution_csv,
)
from lauelab.indexing import load_mask
from lauelab.visualization import plot_q_distribution

data = Path("tests/data/energy")
profile = q_distribution(
    data / "rings.h5",
    geometry=data / "geometry.xml",
    dark=data / "dark.h5",
    mask=load_mask(data / "mask.h5"),
    roi=(5, 73, 7, 91),
    q_first=0.0, q_last=20.0, q_points=201,
)
assert profile.pixel_count.sum() == 5596
assert profile.nonfinite_pixel_count.sum() == 0
assert profile.provenance["normalization"]["factor"] == 5.0
figure = plot_q_distribution(profile)

with TemporaryDirectory() as output:
    output = Path(output)
    save_q_distribution(profile, output / "profile.h5")
    export_q_distribution_csv(profile, output / "profile.csv")
    reopened = load_q_distribution(output / "profile.h5")
    np.testing.assert_array_equal(reopened.intensity_mean, profile.intensity_mean)
    reopened_figure = plot_q_distribution(reopened)
```

In a notebook, display `figure` to inspect the profile. The plot uses blue points and a dashed line, linear axes, Q in `nm⁻¹`, inward ticks, mirrored axes, and a y minimum of zero. Negative intensities are included in the arrays; change the returned figure's y range to display them.

## Select an input and detector

Pass a 2D NumPy array, a supported 34-ID-E HDF5 frame, or a {class}`~lauelab.indexing.ScanFrame` for either the primary image or the dark. A `ScanFrame` identifies one reconstructed point and depth index. Raw 3D stacks are not accepted.

Images have shape `(ny, nx)`, and `image[y, x]` accesses pixel `(x, y)`. Full-detector `start` and `group` use `(x, y)`. Coordinate conversion uses the fractional center of each grouped pixel. `depth` is in µm in the [detector geometry convention](geometry.md). Stored `start` and `group` take precedence over call arguments. An explicit `depth`, including zero, overrides the stored depth. See [Frame input](frame-input.md) for the input layout.

An HDF5 origin or binning pair must contain both axes or neither: `startx` with `starty`, and `binx` with `biny`. The function raises `InputError` for an incomplete pair in either a primary or dark image. When both axes of a primary field are absent, call arguments or their defaults apply. If you supply a dark without coordinate metadata, the function assumes it matches the primary image. Missing or nonfinite stored depth is treated as absent; the default is zero unless you pass an explicit finite `depth`.

The function selects a detector using the ID in the effective metadata or the sole active detector in the geometry. If neither is available, supply `detector_id` or `detector_index`. The function raises `InputError` for conflicting selections.

```{warning}
`detector_index` is a physical geometry slot, not its position among active detectors. Slots can be sparse; the synthetic geometry uses slot 2.
```

## Establish photon energy and beam mode

Photon energy must be finite and positive. The `energy_kev` argument takes precedence over energy in supplied metadata, which takes precedence over file energy. Supplied {class}`~lauelab.indexing.FrameMetadata` or mapping fields override other file metadata. The provenance contains the original values and explicit overrides.

Confirm monochromatic illumination with reliable `mono_mode="monochromatic"` metadata or an explicit `monochromatic=True` declaration. An `incident_energy` value alone is insufficient. If white-beam mode is recorded in either the file or supplied metadata, pass both `monochromatic=True` and a nonempty `monochromatic_reason`. This requirement applies even when you override the photon energy or mode metadata.

(energy-corrections)=
## Choose corrections

Choose a normalization mode. The default is `normalization="i0"`; all quantities required by the selected mode must be positive and finite:

| Mode | Required metadata | Effect after direct dark subtraction |
|---|---|---|
| `"none"` or `None` | None | No scalar correction |
| `"exposure"` | `exposure_seconds` | Divide by exposure in seconds |
| `"i0"` | `exposure_seconds`, `i0_counts`, `scaler_count_time_seconds` | Normalize to exposure and I0, including the `1e5` scale |

When `i0_gain` is omitted, the function uses a nominal gain of `1e9` and records the assumption in the provenance. Supplied `i0_gain` must be positive and finite. Detector gain is a separate quantity and cannot substitute for I0 gain. Monitor metadata must be scalar or length one. For longer vectors, supply an explicit scalar override, including when processing a `ScanFrame`.

The function raises `InputError` for missing or invalid required quantities. For an array without metadata, supply the required fields or select `normalization="none"`. [The algorithm](../concepts/algorithms/energy.md) defines the correction formula.

A dark must match the entire supplied frame in shape, stored coordinates, binning, units and exposure. The function raises `InputError` for known mismatches and does not rescale or resample the dark. Use `dark_metadata` to override a dark file's metadata. If you supply a dark array without metadata, you are responsible for checking these conditions.

```{warning}
Reconstructed images can contain normalized or scaled intensities. Inspect the recorded reconstruction settings and select corrections appropriate to the stored values. Energy reduction does not undo reconstruction scaling or identify every correction applied to an image.
```

The function does not apply flat-field, detector distortion, solid-angle, polarization, Lorentz or automatic background corrections. Applied corrections and references to unapplied distortion maps are recorded in the provenance. The output is corrected detector intensity; it is not calibrated as an absolute scattering cross section.

(energy-pixels)=
## Select pixels and Q centers

Pass `roi=(y0, y1, x0, x1)` to select the half-open slice `image[y0:y1, x0:x1]`. A mask must match the full supplied image before ROI selection: zero includes a pixel, and nonzero excludes it. Excluded pixels are omitted from both intensity sums and occupancy, including when their intensities are NaN or Inf. The function does not resize or broadcast masks.

Igor's energy-scan routine uses an inclusion mask: `1` includes a pixel and `0` excludes it. To reuse that mask, arrange it in NumPy `(ny, nx)` order and pass `mask=(igor_mask == 0)`. The {func}`~lauelab.indexing.load_mask` helper reads nonzero entries as exclusions, following the peaksearch convention. The `maskNorm` ("Suppress") pedestal correction is not supported. Use `dark` for subtraction of a supplied dark image.

Omit all Q controls to calculate spacing from the selected detector pixels. Alternatively, supply `q_first`, `q_last` and `q_points` together: a finite nonnegative first center, a larger finite last center, and an integer count of at least two. These values specify **sample centers**. Nearest-center assignment rounds half ties away from zero. Pixels whose rounded indices fall outside the grid are omitted and counted in the diagnostics.

If automatic spacing is undefined or the Q span is zero, the function raises `InputError` and requests an explicit grid. The default allocation limit is `max_bins=1_000_000`. Computation and loading check this limit before allocating profile arrays; raise it explicitly for a larger profile. Pixel calculations use bounded blocks, and one source frame is loaded into memory.

## Interpret missing and negative values

| Bin contents | Mean | Sum | Counts |
|---|---|---|---|
| No assigned pixels | NaN | Zero | Zero occupancy |
| Assigned finite pixels, including all zeros | Sum / occupancy | Corrected sum | Positive occupancy |
| An assigned nonfinite intensity or dark value | NaN | NaN | Positive occupancy and nonfinite count |

Nonfinite intensities affect only their assigned bins. You can inspect a profile in which every occupied bin has unavailable intensity by using its counts and diagnostics. The function raises `InputError` when all selected pixels are masked or no pixels map to the requested grid. Zero and finite negative intensities are valid. Pixel counts are diagnostics; the result does not include statistical uncertainties or error bars.

The function accepts real integer and floating-point dtypes, including `uint32`, `int64`, `uint64`, byte-swapped arrays and noncontiguous arrays. Arithmetic and floating-point outputs use `numpy.float64`. Integers beyond `2**53` can round during conversion; calculations are not exact for arbitrary wide integers. Finite arithmetic overflow raises `InputError`. The function does not modify its inputs. The result contains independent, read-only arrays, and each access to `provenance` returns a copy of the metadata and settings.

## Save or exchange a result

Use {func}`~lauelab.energy.save_q_distribution` to write an HDF5 file containing profile arrays, geometry, dimensioned settings, original and effective metadata, assumptions, diagnostics, and input, dark and mask content hashes. Source pixel arrays are not embedded in the file. You can load and plot the saved profile without source files; recomputation requires the original inputs.

Saving, validation and loading check the selection and calibration settings. They reject nonpositive binning or detector dimensions, nonpositive physical sizes, nonfinite transforms, and a frame or ROI outside its recorded bounds.

Use {func}`~lauelab.energy.export_q_distribution_csv` to write five numeric columns with comment lines identifying units and normalization. Skip lines beginning with `#` when reading the CSV. Both export functions raise `FileExistsError` for an existing destination unless you pass `overwrite=True`.

See the [API reference](../reference/energy.md) for signatures, the [format description](../development/energy-format.md) for the file layout, and the [algorithm](../concepts/algorithms/energy.md) for equations and validation evidence.

(energy-scan)=
## Reduce an energy scan

An energy scan measures the same sample position at a series of photon energies. A pixel at a fixed scattering angle samples a different Q at each energy, so the frames of one position together fill a Q range wider than one frame covers. {func}`~lauelab.energy.q_scan` assigns every included pixel of every frame to one shared grid of Q centers and adds the samples of the frames that belong to the same position. The mean of a bin is the sum of the normalized, dark-corrected samples divided by their number.

The example below gives the synthetic ring image four energies and two sample positions in place of measured frames, so that it runs without a beamline file:

```python
from lauelab.energy import q_scan, save_q_scan, load_q_scan

frames = [data / "rings.h5"] * 4
metadata = [
    {"energy_kev": 11.98, "sample_position": (0.0, 0.0, 0.0)},
    {"energy_kev": 12.00, "sample_position": (0.0, 0.0, 0.0)},
    {"energy_kev": 12.04, "sample_position": (5.0, 0.0, 0.0)},
    {"energy_kev": 12.06, "sample_position": (5.0, 0.0, 0.0)},
]
scan = q_scan(
    frames,
    geometry=data / "geometry.xml",
    metadata=metadata,
    dark=data / "dark.h5",
    mask=load_mask(data / "mask.h5"),
    roi=(5, 73, 7, 91),
)
assert scan.intensity_mean.shape == (2, len(scan.q_nm_inv))
assert scan.frame_position_index.tolist() == [0, 0, 1, 1]
np.testing.assert_array_equal(scan.sample_position_um[:, 0], [0.0, 5.0])

with TemporaryDirectory() as output:
    path = save_q_scan(scan, Path(output) / "scan.h5")
    reopened = load_q_scan(path)
    np.testing.assert_array_equal(reopened.intensity_mean, scan.intensity_mean)
```

`scan.intensity_mean` has shape `(n_positions, n_q)`. `scan.sample_position_um` and `scan.depth_um` contain the coordinates of each position. Arrays whose names begin with `frame_` contain one value per input frame: the position it belongs to, its energy, the depth used for Q, its recorded sample position, its normalization factor and its number of pixels on the grid. `scan.provenance["frames"]` identifies each frame's file, point, depth index and content hash.

### Select the frames

Pass a {class}`~lauelab.reconstruct.ScanReader` to reduce every depth of every point of a reconstructed energy-wire scan, in manifest order and then by increasing depth index, for example `q_scan(ScanReader("scan.h5"), geometry="geometry.xml", normalization="none")`. Every point must be complete. To reduce part of a running scan, pass a list of {class}`~lauelab.indexing.ScanFrame` references instead. You can also pass a list of 34-ID-E HDF5 frame paths or 2D arrays, or mix the three kinds.

All frames must have the same stored shape, start, group, detector and intensity units. One `roi`, `mask` and `dark` apply to every frame; the dark must match each frame as described in {ref}`Choose corrections <energy-corrections>`.

Each frame's energy, normalization quantities and recorded sample position come from its file. `metadata` overlays them: pass one mapping for every frame, or a sequence with one mapping per frame. The `sample_position` key is the recorded `(x, y, z)` in µm. `depth` is one value for every frame or a sequence with one value per frame; it overrides stored depths. A frame without a stored or explicit depth uses zero for Q.

Normalization is calculated for each frame from its own metadata. A reconstructed point records one monitor value per raw wire-scan frame, and the default `normalization="i0"` raises `InputError` for such a vector. If the reconstruction already normalized the intensities, select `normalization="none"` or `"exposure"`. Otherwise supply one scalar `i0_counts` per frame in `metadata`, and one scalar `scaler_count_time_seconds` when the point also records a vector of count times.

### Define the positions

By default, frames belong to the same position when their recorded `x`, `y`, `z` and depth agree. Along each coordinate, the sorted values are divided where two adjacent values differ by more than `position_tolerance_um` (default 0.1 µm). If one resulting group spans more than the tolerance, the function raises `InputError`: the coordinate drifts continuously, or the tolerance is coarser than the scan step. A coordinate that no frame records does not divide the frames; when no frame records any of the `group_by` coordinates and there is more than one frame, the function raises `InputError`; pass `group_by=()` to pool every frame. A coordinate recorded for some frames but not for others raises `InputError`.

Use `group_by` to select the coordinates that define a position: `group_by=("depth",)` adds every lateral position at each depth, and `group_by=()` adds every frame into one profile. To define positions yourself, pass `position_labels` with one `str` or `int` label per frame instead of `group_by`. Positions are ordered by their first frame.

The position coordinate along each axis is the mean of its frames' values when they all record it and agree within the tolerance; otherwise it is NaN, because a mean of different locations is not a measured location. `depth_um` is NaN for a position whose frames record no depth, even though Q was calculated at zero depth.

### Choose the Q grid

Pass `q_first`, `q_last` and `q_points` to specify the centers explicitly, as for one image. Frames whose pixels all fall outside an explicit grid are allowed and listed in `provenance["diagnostics"]["frames_outside_grid"]`.

Omit the three values for the automatic grid. Its endpoints are the smallest and largest pixel Q over all frames. Its spacing is 1.1 times the largest of three Q steps at the highest energy: one stored pixel in x, one stored pixel in y at the ROI midpoint, and the step that the energy increment causes at that pixel. [The algorithm](../concepts/algorithms/energy.md) defines these quantities. The allocation limit `max_bins` applies to `n_positions × n_q`, default 20,000,000.

Frames whose selected pixels are all zero are included and listed in `provenance["diagnostics"]["all_zero_frames"]`. Check this list for shuttered or failed acquisitions.

(energy-fit)=
## Fit the peaks and calculate strain

{func}`~lauelab.energy.fit_q_peaks` fits one peak and a constant background to every profile. It takes arrays, so it fits a {class}`~lauelab.energy.QScan`, a {class}`~lauelab.energy.QDistribution` or profiles from another source:

```python
from lauelab.energy import fit_q_peaks

d0_nm = 2 * np.pi / 6.5   # reference spacing of the reflection, nm
fits = fit_q_peaks(scan.q_nm_inv, scan.intensity_mean, shape="gaussian",
                   window=(5.6, 7.4), d0_nm=d0_nm)
assert fits.success.all() and fits.errors_valid.all()
assert fits.strain.shape == (2,)
# The second position's frames have higher energies, so its ring is at higher Q:
# a smaller spacing and a more negative strain.
assert fits.center_nm_inv[1] > fits.center_nm_inv[0] and fits.strain[1] < fits.strain[0]
for (x, y, z), strain, error in zip(scan.sample_position_um, fits.strain, fits.strain_error):
    print(f"x={x:g} um: strain {strain:.2e} +/- {error:.1e}")

single = fit_q_peaks(profile.q_nm_inv, profile.intensity_mean, shape="gaussian", window=(5.6, 7.4))
assert single.center_nm_inv.shape == ()
```

Every result array has the leading shape of the intensity: `(n_positions,)` for a scan and `()` for one profile. `status` is `"fitted"`, `"no_peak"`, `"too_few_points"` or `"failed"`; values of unfitted profiles are NaN. A profile that cannot be fitted does not raise an exception. A fit whose amplitude is not positive is `"no_peak"`. `"fitted"` does not mean that a peak is present: noise can be fitted too, so compare `amplitude` with `amplitude_error`.

`shape` selects `"lorentzian"` (the Igor default), `"gaussian"` or `"voigt"`. `amplitude` is the height above the background at the center, `area` is the integral above the background in intensity units × `1/nm`, and `fwhm_nm_inv` is the full width at half maximum. For a Voigt profile, `gaussian_fwhm_nm_inv` and `lorentzian_fwhm_nm_inv` contain the component widths.

`window=(q_lo, q_hi)` fits the points in that Q range for every profile. Without `window`, each profile's points from its maximum to the first point below half maximum on each side are fitted, as in Igor. A wide window with other reflections or a sloping background in it changes the fitted center; select a window around one reflection.

With `d0_nm`, `strain` is $d/d_0-1=Q_0/Q_c-1$, where $Q_0=2\pi/d_0$ and $Q_c$ is the fitted center. Positive strain is tensile: the spacing of the diffracting planes is larger than the reference. It is the normal strain along the scattering vector of the selected reflection only, not a strain tensor.

`*_error` values are standard errors calculated from the fit residuals of an unweighted fit; they are not calibrated measurement uncertainties. They are conditional on the reflection assignment, the reference spacing, the photon energy and the geometry calibration. `errors_valid` is false, and the errors are NaN, when the fit has no residual degrees of freedom, a singular Jacobian or a width at its lower bound; the fitted values remain.
