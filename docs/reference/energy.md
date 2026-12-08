# Monochromatic energy reduction

Use `lauelab.energy` to calculate mean intensity versus Q from one monochromatic image or from the frames of an energy scan, and to fit a peak to each profile. See [Reduce monochromatic images and energy scans](../guides/energy.md) for examples, [the algorithm](../concepts/algorithms/energy.md) for scientific conventions, and [the file formats](../development/energy-format.md) for storage.

## Compute and inspect one image

```{eval-rst}
.. currentmodule:: lauelab.energy

.. autofunction:: q_distribution

.. autoclass:: QDistribution
   :members: provenance, intensity_label, intensity_units
```

The five read-only arrays have the same shape `(n,)`: `q_nm_inv`, `intensity_mean`, `intensity_sum`, `pixel_count`, and `nonfinite_pixel_count`. Floating-point arrays use `numpy.float64`; count arrays use `numpy.int64`. Mean intensity is NaN in empty bins. Bins containing nonfinite intensities have NaN sums and means. Use `pixel_count` and `nonfinite_pixel_count` to distinguish these cases.

## Save, load and export one image

```{eval-rst}
.. currentmodule:: lauelab.energy

.. autofunction:: save_q_distribution

.. autofunction:: load_q_distribution

.. autofunction:: validate_q_distribution_file

.. autofunction:: export_q_distribution_csv
```

The validator checks arrays in bounded slices. Computation and validation raise `InputError` for invalid requests or malformed profile content. Opening a saved file can raise `OSError`. Saving a manually constructed result requires complete provenance in the schema produced by `q_distribution`.

## Reduce an energy scan

```{eval-rst}
.. currentmodule:: lauelab.energy

.. autofunction:: q_scan

.. autoclass:: QScan
   :members: provenance, intensity_label, intensity_units

.. autofunction:: save_q_scan

.. autofunction:: load_q_scan

.. autofunction:: validate_q_scan_file
```

Profile arrays have shape `(n_positions, n_q)` and follow the same rules as those of `QDistribution`. Saving a manually constructed `QScan` requires complete provenance in the schema produced by `q_scan`. No CSV export is provided for scans; save them as HDF5.

## Fit peaks

```{eval-rst}
.. currentmodule:: lauelab.energy

.. autofunction:: fit_q_peaks

.. autoclass:: QPeakFits
   :members: success, settings
```

Fits are not saved; calculate them again from a saved `QScan` or `QDistribution`.

## Plot

Use {func}`~lauelab.visualization.plot_q_distribution` to plot a computed or loaded `QDistribution`. The function does not read source files, recalculate the profile or write a file. Customize the returned Plotly figure with `layout_update` or per-role `trace_update` options.
