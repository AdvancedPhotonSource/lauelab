# Strain-result format

Standalone strain-results files use root `format="lauelab-strain-results"` and an integer `version`. Version 1 stores one HDF5 group per fit and accepts any collection of results. Version 2 stores one row per fit in columns; it contains the fits of one indexing-results file with one configuration and reference, and it can contain residual-cutoff results. {func}`~lauelab.strain.load_strain_results` reads both versions.

## Version 1

Version-1 files use `version=1`. Root metadata identifies creation time, package version, `strain_measure="deviatoric Biot stretch"`, `scale_convention="reference volume"`, `shear_convention="tensor"` and result count.

The ordered groups `/results/0`, `/results/1`, and so on each contain one successful or failed fit. Saving a single result is a one-item collection; loading always returns a list. An empty collection is valid.

| Fields | Storage | Meaning |
|---|---|---|
| `status` | Scalar int8 HDF5 enum | `converged=0`, `insufficient_support=1`, `ill_conditioned=2`, `nonconverged=3`, `invalid_input=4` |
| `message`, `coordinates`, `fit_mask`, `provenance_json` | Scalar UTF-8 strings | Diagnostic explanation, conventions and effective settings |
| `n_parameters`, `rank`, `nfev` | int64 scalars | Fit/support diagnostics |
| `condition_number` | float64 scalar | Dimensionless joint Jacobian condition, infinity if unavailable |
| `tensor`, `rotation` | float64 `(3,3)` | Dimensionless tensor and fitted orientation |
| `reciprocal`, `reference_reciprocal` | float64 `(3,3)` | Reciprocal rows in `1/nm`, including `2*pi` |
| `cell_parameters`, `working_cell_parameters` | float64 `(6,)` | Final volume-normalized and pre-normalization fitted `a,b,c,alpha,beta,gamma`, respectively; lengths in nm and angles in degrees |
| `predicted_qhat`, `predicted_xy`, `angular_residual_deg` | float64 `(n,3)`, `(n,2)`, `(n,)` | Predictions and errors aligned to measurement rows |
| `measurements/qhat`, `measurements/xy` | float64 `(n,3)`, `(n,2)` | Actual direction inputs and available zero-based frame centroids |
| `measurements/hkl`, `measurements/peak_indices` | int64 `(n,3)`, `(n,)` | Miller indices and original measured-peak IDs |
| `measurements/initial_reciprocal` | float64 `(3,3)` | Starting reciprocal rows; availability recorded separately |
| `measurements/frame_id_json`, `measurements/pattern_index` | UTF-8 JSON scalar, int64 scalar | Source identity without conflating string/integer frame IDs |
| `measurements/provenance_json` | UTF-8 scalar | Source precision, selections, effective calibration snapshot and input fingerprint |

NaN marks unavailable numerical arrays, including unsuccessful tensors and direction-only pixel columns. Missing initial lattices for invalid-input batch records use a false boolean `has_initial` attribute and an all-NaN stored matrix. These are not zero-strain measurements.

Dimensioned arrays have a `units` attribute; dimensionless tensors, rotations, directions and indices have none. The mixed cell-parameter arrays have `component_units=["nm","nm","nm","deg","deg","deg"]` instead of a single unit. Effective native reference parameters, frozen-value policy, initial projection, optimizer controls and empirical-parity status are retained. Pixel-based measurements include detector calibration parameters and the loaded geometry XML snapshot where available; saved results do not depend on a mutable source geometry path.

Loading validates the marker/version, group counts, scalar types, array shapes/dtypes/units, identity/HKL validity and owned result model. Successful results additionally require finite scientific fields, a proper fitted rotation, reference-volume agreement, and consistency among lattices, tensors, cell parameters, predicted directions and angular errors. This is structural/numerical validation, not an independent check of calibration quality or phase correctness.

Saving writes a temporary file beside the destination, validates by loading, closes the file, then uses the package publication helper. Default publication refuses to overwrite an existing destination. Original indexing inputs cannot be used as destinations.

CSV exports have two row granularities: one per result and one per reflection. Both identify result index, source frame/pattern identity, status, coordinates, strain measure, scale and shear convention. The catalogue includes fitted orientation/reciprocal matrices, tensor components and support diagnostics. The reflection table includes measured/predicted pixels, angular residuals and predicted energy. CSV is an exchange view; HDF5 retains the complete evidence and provenance. The two CSV files are individually published, not an atomic pair.

This standalone collection uses per-fit groups rather than the flat ragged tables in an indexing catalogue. Each group is an independent result with its own reference, model, calibration snapshot and available/failed arrays. The format is written as a complete collection, not an appendable scan. Effective settings and provenance are stored as JSON objects; the scientific arrays and diagnostics remain directly accessible HDF5 datasets.

Version 1 cannot store residual-cutoff evidence. Saving a result with `initial_angular_residual_deg`, `trim_skipped=True` or a removed reflection in version 1 raises `InputError`. Version 2 stores only fits prepared from an indexing-results HDF5 file, so cutoff results of direct arrays, a `FrameResult`, a `ResultSet` or an indexing XML file cannot be saved in either version; `export_strain_csv` exports them.

## Version 2

Version 2 is written by `StrainRefiner.refine_scan` and by `save_strain_results(results, path, version=2)`. Each fit is one row of the datasets in `/results`, and each of its reflections is one row of the datasets in `/reflections`. Every dataset is contiguous and uncompressed. `N` is the number of fits and `M` the number of reflections; an empty file has `N=M=0` and `reflection_offsets=[0]`.

```text
/
  @format="lauelab-strain-results"  @version=2  @count=N
  @created  @lauelab_version
  @strain_mode="deviatoric"  @strain_measure="deviatoric Biot stretch"
  @scale_convention="reference volume"  @shear_convention="tensor"
  @von_mises_convention="lauego_sqrt_3_2"
  @result_coordinates  @default_coordinates="beamline"
  source/
    @indexing_format  @indexing_version  @indexing_sha256  @indexing_path
    @indexing_method?  @centroid_source_dtype
    @crystal_name?  @space_group?  @setting?
    geometry_xml?  reference_cell  reference_reciprocal
  fit/
    @fit_mask  @max_nfev  @condition_limit
    @max_residual_deg  @min_reflections  @cutoff_policy
  results/          (N rows; reflection_offsets has N+1)
  reflections/      (M rows)
  provenance/
    measurement_common_json  selection_common_json
    frame_index  frame_selection_json  measurement_row_json
    fit_common_json  fit_row_json
    effective_initial_parameters_nm_deg  effective_initial_rotation  optimality
```

`/source` identifies the indexing-results file by its path, SHA-256, format, version, the `/run` `program` attribute (`indexing_method`) and the stored centroid dtype. `crystal_name`, `space_group` and `setting` are those of the strain reference when it is a `Crystal`. `reference_cell` contains a, b, c in nm and alpha, beta, gamma in degrees; `reference_reciprocal` contains the reference reciprocal rows a\*, b\*, c\* in `1/nm`, including `2*pi`. `geometry_xml` is present when more than half of the fits used the same geometry XML (see below).

`/fit` contains the effective settings. `max_residual_deg` is NaN and `min_reflections` is 0 when they are not set. `cutoff_policy="one_pass_initial_angular_residual"` names the cutoff rule in the {ref}`algorithm <strain-residual-cutoff>`.

| `/results` dataset | Storage | Meaning |
|---|---|---|
| `frame_index` | int32 `(N,)` | Row of the parent frame in `/frames` of the indexing file |
| `frame_id` | int32 or UTF-8 `(N,)` | Parent frame ID, with the parent's type |
| `pattern_index` | int16 `(N,)` | Pattern rank, from the parent `/patterns/rank` |
| `source_pattern_row` | int64 `(N,)` | Row of the pattern in the parent `/patterns`; unique |
| `sample_positions`, `depths` | float64 `(N,3)`, `(N,)`, µm | Copied from the parent `/frames`; a depth given to `refine` is in the provenance (`depth_um`) |
| `status` | int8 enum `(N,)` | `converged=0`, `insufficient_support=1`, `ill_conditioned=2`, `nonconverged=3`, `invalid_input=4` |
| `message` | UTF-8 `(N,)` | Optimizer or input-error message |
| `tensor_beamline`, `tensor_crystal` | float64 `(N,3,3)` | Deviatoric strain in beamline and crystal components, tensor shear; NaN for unsuccessful fits |
| `tensor_requested` | float64 `(N,3,3)` | Present when `result_coordinates` is `"sample"` or `"xhf"` |
| `principal_strains` | float64 `(N,3)` | Ascending eigenvalues, columns `min`, `mid`, `max` |
| `von_mises_strain` | float64 `(N,)` | `sqrt(1.5 * sum(E_dev**2))` |
| `rotation` | float64 `(N,3,3)` | Fitted canonical-cell rotation |
| `initial_reciprocal`, `reciprocal` | float64 `(N,3,3)`, `1/nm` | Starting and refined reciprocal rows, including `2*pi`; NaN when unavailable |
| `cell_parameters`, `working_cell_parameters` | float64 `(N,6)` | As in version 1, with `component_units` |
| `rms_error_deg`, `rms_kept_error_deg` | float64 `(N,)`, deg | RMS angular error over all and over kept reflections |
| `condition_number` | float64 `(N,)` | Infinity when unavailable |
| `n_parameters`, `rank` | int16 `(N,)` | Fit diagnostics |
| `nfev` | int64 `(N,)` | Function evaluations of the reported fit |
| `n_reflections_input`, `n_reflections_kept` | int32 `(N,)` | Input reflections and reflections in the reported fit |
| `trim_skipped` | uint8 `(N,)` | 1 when the cutoff guardrail kept every reflection |
| `reflection_offsets` | int64 `(N+1,)` | Result `i` has `/reflections` rows `reflection_offsets[i]` to `reflection_offsets[i+1] - 1` |

| `/reflections` dataset | Storage | Meaning |
|---|---|---|
| `peak_index` | int32 `(M,)` | Measured-peak index in the parent frame |
| `hkl` | int16 `(M,3)` | Miller indices |
| `measured_qhat`, `predicted_qhat` | float64 `(M,3)` | Unit scattering directions, beamline coordinates |
| `measured_xy`, `predicted_xy` | float64 `(M,2)`, pixel | Zero-based frame pixels |
| `angular_residual_deg` | float64 `(M,)`, deg | Error of the reported fit |
| `initial_angular_residual_deg` | float64 `(M,)`, deg | Error of the fit to all reflections; present when a cutoff is set |
| `predicted_energy_kev` | float64 `(M,)`, keV | Energy predicted by the fitted lattice |
| `kept` | uint8 `(M,)` | 1 for a reflection in the reported fit |

Each dataset has a `description` and `axes` attribute, and `columns`, `coordinates`, `units` or `component_units` where they apply. Dimensionless arrays have no `units`. Reciprocal matrices have `rows="a*,b*,c*"` and `includes_two_pi=True`.

The measurement and fit provenance of each fit (`result.measurements.provenance` and `result.provenance`) is stored as changes to defaults. Reading rebuilds the exact parsed JSON of each fit from these parts:

| `/provenance` dataset | Storage | Meaning |
|---|---|---|
| `measurement_common_json`, `fit_common_json` | UTF-8 scalar | Default value of each top-level key: the value that more than half of the fits contain |
| `selection_common_json` | UTF-8 scalar | Default value of each key of `selection` that describes the parent frame: the value that more than half of the frames contain |
| `frame_index` | int32 `(F,)` | The parent frames of the fits, ascending, one per row of `frame_selection_json` |
| `frame_selection_json` | UTF-8 `(F,)` | Changes of each frame's `selection` keys to `selection_common_json` |
| `measurement_row_json`, `fit_row_json` | UTF-8 `(N,)` | Changes of each fit to its defaults (`"{}"` when none); changes to `selection` are in the key `selection` |
| `effective_initial_parameters_nm_deg`, `effective_initial_rotation`, `optimality` | float64 `(N,6)`, `(N,3,3)`, `(N,)` | The fit provenance keys of these names; NaN when a fit has no such value or one that is not a finite float array of this shape, which its row then contains |

The defaults of a fit are the shared defaults, the defaults of its frame and the values that its columns contain: `centroid_sha256` (SHA-256 of `measured_xy`) and `depth_um` (`depths`) of the measurement; `frame_id`, `frame_index`, `source_pattern_row`, `sample_position`, `depth` and `source_peak_indices` (the `peak_index` rows) of `selection`; `initial_reciprocal` of the fit. A row contains only the values that differ, such as a depth given to `refine` or the full `source_peak_indices` of a reflection subset. A row or frame that lacks a default key lists it in the reserved key `"$absent"`, so that a missing key and a null value stay distinct; provenance that contains `"$absent"` cannot be saved, and a row that lists a key as absent and also sets it (or supplies a finite typed provenance value for it), or lists a key that has no default, is refused. Values are compared as JSON, so `1`, `1.0` and `true` differ. A default text `geometry_xml` is stored in `/source/geometry_xml` instead of the shared JSON. Version-2 provenance requires each fit's `selection` to contain `frame_id`, `frame_index`, `source_pattern_row`, `sample_position`, `depth` and `frame_pattern_rows`, the parent's first and end row of the frame's patterns.

Writing checks dtype ranges before casting (HKL in int16, peak indices in int32), shapes, the source and settings of every fit, unique `source_pattern_row` and unique `(frame_index, pattern_index)`, the offsets (`reflection_offsets[0]=0`, nondecreasing, last value `M`, differences equal to `n_reflections_input`), the kept counts, and that converged fits have finite tensors, full rank and redundant kept reflections while other fits have NaN tensors. The file is written beside the destination, closed, reopened and checked again by {class}`~lauelab.strain.StrainDataset`, then published. Existing destinations and the source indexing file are refused as described above.

Writing also checks each fit's parent columns against its `selection` (below) and that each parent frame has one frame ID, sample position and depth.

`StrainDataset.open` performs the same structural checks with whole-column reads and checks the shared defaults against `/fit` and `/source`. `load_strain_results`, `StrainDataset.result` and `StrainDataset.validate_strict` also rebuild each `StrainResult`, which repeats its numerical checks of lattice, rotation, tensor, predictions and residual cutoff, and then check, for each fit:

- `tensor_beamline`, `tensor_crystal`, `tensor_requested`, `principal_strains`, `von_mises_strain`, `rms_error_deg`, `rms_kept_error_deg` and `predicted_energy_kev` against the values recomputed from the result, with tolerances that admit only another machine's rounding (absolute `1e-13` for strain, relative `1e-12` for errors and energies);
- `n_reflections_input` and `n_reflections_kept` against the reflections;
- `frame_id`, `frame_index`, `source_pattern_row`, `sample_positions` and `depths` against the rebuilt `selection`, and `source_pattern_row` against `frame_pattern_rows[0] + pattern_index`, below `frame_pattern_rows[1]`;
- the fit settings, reference and source of its provenance against `/fit`, `/source` and `result_coordinates`.

`validate_strict` and `load_strain_results` also check that each parent frame has one frame ID, sample position and depth, and each frame ID one parent frame. `validate_strict` builds the results in batches without keeping them. These checks find values that disagree with each other; they do not find a change made consistently to every copy of a value.
