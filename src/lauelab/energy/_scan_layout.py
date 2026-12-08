# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Complete required dataset layout of Q-scan format version 1.

An incompatible path, meaning or dtype change requires a new version. Optional
additions may retain version 1. Shapes use n_q ("q"), n_positions ("p") and
n_frames ("f"). Counts and matrices are dimensionless. The by_intensity and
by_normalization markers resolve units from the recorded correction mode and
intensity units, as in the Q-distribution format.
"""

from . import _layout

FORMAT = "lauelab-q-scan"
VERSION = 1

# path -> (QScan attribute, dtype, symbolic shape, units)
ARRAYS = {
    "q_nm_inv": ("q_nm_inv", "float64", ("q",), "1/nm"),
    "profiles/intensity_mean": ("intensity_mean", "float64", ("p", "q"), "by_intensity"),
    "profiles/intensity_sum": ("intensity_sum", "float64", ("p", "q"), "by_intensity"),
    "profiles/pixel_count": ("pixel_count", "int64", ("p", "q"), None),
    "profiles/nonfinite_pixel_count": ("nonfinite_pixel_count", "int64", ("p", "q"), None),
    "positions/sample_position_um": ("sample_position_um", "float64", ("p", 3), "um"),
    "positions/depth_um": ("depth_um", "float64", ("p",), "um"),
    "positions/frame_count": ("frame_count", "int64", ("p",), None),
    "frames/position_index": ("frame_position_index", "int64", ("f",), None),
    "frames/energy_kev": ("frame_energy_kev", "float64", ("f",), "keV"),
    "frames/depth_um": ("frame_depth_um", "float64", ("f",), "um"),
    "frames/sample_position_um": ("frame_sample_position_um", "float64", ("f", 3), "um"),
    "frames/normalization_factor": ("frame_normalization_factor", "float64", ("f",), "by_normalization"),
    "frames/pixel_count": ("frame_pixel_count", "int64", ("f",), None),
}
# Per-frame correction quantities, NaN where the correction mode does not use them.
FRAME_NORMALIZATION = {
    "frames/exposure_seconds": ("exposure_seconds", "s"),
    "frames/i0_counts": ("i0_counts", "unspecified"),
    "frames/scaler_count_time_seconds": ("scaler_count_time_seconds", "s"),
    "frames/i0_gain": ("i0_gain", "unspecified"),
}
# path -> (dtype, shape, units). UTF-8 scalar text is denoted by 'text'.
SETTINGS = {
    "parameters/start": ("int64", (2,), "pixel"),
    "parameters/group": ("int64", (2,), None),
    "parameters/roi": ("int64", (4,), "pixel"),
    "parameters/hc_kev_nm": ("float64", (), "keV nm"),
    "parameters/normalization": ("text", (), None),
    "parameters/position_tolerance_um": ("float64", (), "um"),
    **{path: value for path, value in _layout.SETTINGS.items() if path.startswith(("geometry/", "provenance/"))},
}
