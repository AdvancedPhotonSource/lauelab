# Changelog

## Unreleased

Energy scans and Q-peak fits in `lauelab.energy`, derived from LaueGo `EnergyScansN.ipf`:

- `q_scan` reduces the frames of an energy scan (a `ScanReader`, or a list of arrays, HDF5 frames and `ScanFrame` references) to one Q profile per sample position, with per-frame normalization, a shared Q grid and positions grouped by recorded coordinates, `group_by` or `position_labels`. It returns a `QScan` with per-frame energies, depths, positions and normalization factors.
- `save_q_scan`, `load_q_scan` and `validate_q_scan_file` write, read and check the new `lauelab-q-scan` HDF5 format, version 1.
- `fit_q_peaks` fits a Lorentzian, Gaussian or Voigt peak and a constant background to profiles of shape `(..., n_q)`, with Igor's half-maximum window or an explicit window, standard errors, and the lattice strain `d/d0 - 1` for a reference spacing. A fit with a non-positive amplitude is reported as `no_peak`.

## 0.3.0

Strain refinement in `lauelab.strain`:

- `StrainResult.principal_strains` and `max_shear_strain`, and `principal_strains()` for tensor stacks.
- An optional one-pass angular-residual cutoff (`max_residual_deg`, `min_reflections`): reflections with larger errors in the fit to all reflections are removed and the rest are fitted once more, unless too few would remain. Results record `kept`, `initial_angular_residual_deg` and `trim_skipped`.
- `StrainRefiner.refine_scan` fits the patterns of an indexing-results file in worker processes, with progress and cooperative stop, and returns the same results for any number of workers.
- Strain-results format version 2 stores one row per fit and per reflection in columns; `StrainDataset` reads it. `load_strain_results` reads versions 1 and 2. Version 1 refuses cutoff results.
- Each fit from an indexing-results file records its parent frame and pattern rows and the file's SHA-256. Geometry read from a results file is recorded by its XML; `geometry_path` is None.
- `StrainResult` refuses a `kept` mask or `trim_skipped` flag that disagrees with its recorded cutoff and `cutoff_outcome`.

`Geometry` keeps the bytes of the file it loaded and parses a private copy of them, so that what it records and what it computes with cannot differ when the file changes during loading.

## 0.2.0

First release on PyPI, with a binary wheel for Linux x86-64.

The native CPU code no longer requires GSL. Peak fits use MINPACK's Levenberg–Marquardt routines. Fitted values differ from pre-0.2.0 builds at the rounding level. Reconstruction and orientation refinement results are unchanged. See [Numerical solvers in the native code](https://advancedphotonsource.github.io/lauelab/development/index.html#numerical-solvers-in-the-native-code).
