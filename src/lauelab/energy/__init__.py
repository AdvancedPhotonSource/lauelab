# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Monochromatic reduction to mean detector intensity versus Q, and Q-peak fitting.

q_distribution reduces one image; q_scan reduces the frames of an energy scan
to one profile per sample position; fit_q_peaks fits a peak to each profile
and calculates lattice strain from a reference d-spacing.
"""

from ._core import QDistribution, q_distribution
from ._fit import QPeakFits, fit_q_peaks
from ._io import (
    export_q_distribution_csv, load_q_distribution, save_q_distribution,
    validate_q_distribution_file,
)
from ._scan import QScan, q_scan
from ._scan_io import load_q_scan, save_q_scan, validate_q_scan_file

__all__ = [
    "QDistribution", "q_distribution", "save_q_distribution", "load_q_distribution",
    "export_q_distribution_csv", "validate_q_distribution_file",
    "QScan", "q_scan", "save_q_scan", "load_q_scan", "validate_q_scan_file",
    "QPeakFits", "fit_q_peaks",
]
