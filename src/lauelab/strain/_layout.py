# Copyright © 2026 UChicago Argonne, LLC. All rights reserved.
# Full license accessible at https://github.com/AdvancedPhotonSource/lauelab/blob/main/LICENSE
"""Standalone strain-result layouts: version 1 (one group per fit) and 2 (columnar)."""

import h5py

from lauelab._hdf5 import UTF8

FORMAT = "lauelab-strain-results"
VERSION = 1
SUPPORTED_VERSIONS = (1, 2)
STATUSES = (
    "converged",
    "insufficient_support",
    "ill_conditioned",
    "nonconverged",
    "invalid_input",
)
STATUS_CODES = {name: code for code, name in enumerate(STATUSES)}
STATUS_TYPE = h5py.enum_dtype(STATUS_CODES, basetype="i1")
CELL_UNITS = ("nm", "nm", "nm", "deg", "deg", "deg")
ARRAYS = {
    "tensor": ((3, 3), None),
    "reciprocal": ((3, 3), "1/nm"),
    "reference_reciprocal": ((3, 3), "1/nm"),
    "rotation": ((3, 3), None),
    "cell_parameters": ((6,), CELL_UNITS),
    "working_cell_parameters": ((6,), CELL_UNITS),
    "predicted_qhat": ((None, 3), None),
    "predicted_xy": ((None, 2), "pixel"),
    "angular_residual_deg": ((None,), "deg"),
}
TEXT = ("message", "coordinates", "fit_mask", "provenance_json")
DIAGNOSTICS = ("n_parameters", "rank", "condition_number", "nfev")

# Version 2 stores one row per fit in /results and one row per reflection in
# /reflections, joined by /results/reflection_offsets.
CUTOFF_POLICY = "one_pass_initial_angular_residual"
# Key of a per-row provenance remainder that lists the shared keys the row lacks.
ABSENT = "$absent"
ROOT_ATTRIBUTES = {
    "strain_mode": "deviatoric",
    "strain_measure": "deviatoric Biot stretch",
    "scale_convention": "reference volume",
    "shear_convention": "tensor",
    "von_mises_convention": "lauego_sqrt_3_2",
    "default_coordinates": "beamline",
}
STATUS_LEGEND = ", ".join(f"{name}={code}" for name, code in STATUS_CODES.items())
XYZ = ("x", "y", "z")
CELL = ("a", "b", "c", "alpha", "beta", "gamma")
MATRIX = ("result", "row", "column")
RECIPROCAL = {"units": "1/nm", "rows": "a*,b*,c*", "includes_two_pi": True}


def _column(dtype, shape=(), *, axes=None, **attrs):
    axes = axes or ("result",) + (("component",) if shape else ())
    return dtype, shape, {"axes": list(axes), **attrs}


def _reflection(dtype, shape=(), **attrs):
    axes = ("reflection",) + (("component",) if shape else ())
    return dtype, shape, {"axes": list(axes), **attrs}


def _tensor(frame):
    return _column(
        "<f8",
        (3, 3),
        axes=MATRIX,
        coordinates=frame,
        description=(
            f"Deviatoric Biot strain in {frame} components, tensor shear; "
            "NaN for an unsuccessful fit"
        ),
    )


# dtype None marks the frame ID, stored as int32 or UTF-8 text like its parent.
RESULTS = {
    "frame_index": _column(
        "<i4", description="Zero-based row of the frame in the parent /frames datasets"
    ),
    "frame_id": _column(None, description="Frame ID from the parent /frames/frame_ids"),
    "pattern_index": _column(
        "<i2", description="Pattern rank in its frame, from the parent /patterns/rank"
    ),
    "source_pattern_row": _column(
        "<i8", description="Zero-based row of the pattern in the parent /patterns datasets"
    ),
    "sample_positions": _column(
        "<f8",
        (3,),
        units="um",
        columns=list(XYZ),
        source_dataset="/frames/sample_positions",
        description="Sample position of the parent frame",
    ),
    "depths": _column(
        "<f8",
        units="um",
        source_dataset="/frames/depths",
        description="Stored depth of the parent frame; NaN when unavailable",
    ),
    "status": _column(STATUS_TYPE, description=f"Fit outcome: {STATUS_LEGEND}"),
    "message": _column(UTF8, description="Optimizer or input-error message"),
    "tensor_beamline": _tensor("beamline"),
    "tensor_crystal": _tensor("crystal"),
    "principal_strains": _column(
        "<f8",
        (3,),
        columns=["min", "mid", "max"],
        description="Eigenvalues of the deviatoric tensor in ascending order",
    ),
    "von_mises_strain": _column(
        "<f8",
        description="sqrt(1.5 * sum(E_dev**2)), LaueGo vonMisesStrain",
    ),
    "rotation": _column(
        "<f8",
        (3, 3),
        axes=MATRIX,
        description="Fitted proper rotation of the canonical reference cell",
    ),
    "initial_reciprocal": _column(
        "<f8",
        (3, 3),
        axes=MATRIX,
        **RECIPROCAL,
        description="Starting reciprocal lattice of the pattern; NaN when unavailable",
    ),
    "reciprocal": _column(
        "<f8",
        (3, 3),
        axes=MATRIX,
        **RECIPROCAL,
        description=(
            "Refined reciprocal lattice at reference volume; for an "
            "unsuccessful fit the candidate lattice or NaN"
        ),
    ),
    "cell_parameters": _column(
        "<f8",
        (6,),
        component_units=list(CELL_UNITS),
        columns=list(CELL),
        description="Cell parameters of the refined lattice at reference volume",
    ),
    "working_cell_parameters": _column(
        "<f8",
        (6,),
        component_units=list(CELL_UNITS),
        columns=list(CELL),
        description="Fitted cell parameters before reference-volume normalization",
    ),
    "rms_error_deg": _column(
        "<f8", units="deg", description="RMS angular error over all input reflections"
    ),
    "rms_kept_error_deg": _column(
        "<f8", units="deg", description="RMS angular error over the kept reflections"
    ),
    "condition_number": _column(
        "<f8", description="Joint Jacobian condition number; infinity when unavailable"
    ),
    "n_parameters": _column("<i2", description="Free parameters, rotations included"),
    "rank": _column("<i2", description="Rank of the joint Jacobian"),
    "nfev": _column("<i8", description="Function evaluations of the reported fit"),
    "n_reflections_input": _column("<i4", description="Prepared input reflections"),
    "n_reflections_kept": _column("<i4", description="Reflections in the reported fit"),
    "trim_skipped": _column(
        "u1",
        description=(
            "1 when the residual cutoff would keep too few reflections and "
            "the fit to all reflections is reported"
        ),
    ),
    "reflection_offsets": _column(
        "<i8",
        axes=("result_boundary",),
        description=(
            "The reflections of result i are /reflections rows "
            "reflection_offsets[i] to reflection_offsets[i + 1] - 1"
        ),
    ),
}
TENSOR_REQUESTED = _tensor("requested")

REFLECTIONS = {
    "peak_index": _reflection(
        "<i4", description="Measured-peak index within the parent frame"
    ),
    "hkl": _reflection("<i2", (3,), columns=["h", "k", "l"], description="Miller indices"),
    "measured_qhat": _reflection(
        "<f8",
        (3,),
        columns=list(XYZ),
        coordinates="beamline",
        description="Measured unit scattering direction",
    ),
    "predicted_qhat": _reflection(
        "<f8",
        (3,),
        columns=list(XYZ),
        coordinates="beamline",
        description="Unit scattering direction of the fitted lattice; NaN when unavailable",
    ),
    "measured_xy": _reflection(
        "<f8",
        (2,),
        units="pixel",
        columns=["x", "y"],
        description="Zero-based measured centroid in frame pixels",
    ),
    "predicted_xy": _reflection(
        "<f8",
        (2,),
        units="pixel",
        columns=["x", "y"],
        description="Zero-based predicted position in frame pixels; NaN when unavailable",
    ),
    "angular_residual_deg": _reflection(
        "<f8", units="deg", description="Angle between measured and predicted directions"
    ),
    "predicted_energy_kev": _reflection(
        "<f8", units="keV", description="Energy predicted by the fitted lattice"
    ),
    "kept": _reflection("u1", description="1 for a reflection in the reported fit"),
}
INITIAL_RESIDUAL = _reflection(
    "<f8",
    units="deg",
    description="Angular error in the fit to all reflections, compared with the cutoff",
)

_FRAME_JSON = "Per-frame selection provenance: changes to selection_common_json"
# Provenance of each fit, stored as defaults and changes (see _factor).
PROVENANCE = {
    "measurement_common_json": (
        UTF8,
        (),
        {"description": "Default measurement provenance: values that more than half of the fits contain"},
    ),
    "selection_common_json": (
        UTF8,
        (),
        {"description": "Default parent selection: values that more than half of the frames contain"},
    ),
    "frame_index": (
        "<i4",
        (),
        {"axes": ["frame"], "description": "Parent frames of the fits, ascending; rows of frame_selection_json"},
    ),
    "frame_selection_json": (UTF8, (), {"axes": ["frame"], "description": _FRAME_JSON}),
    "measurement_row_json": (
        UTF8,
        (),
        {
            "axes": ["result"],
            "description": "Changes of each fit's measurement provenance to the defaults and the values its columns contain",
        },
    ),
    "fit_common_json": (
        UTF8,
        (),
        {"description": "Default fit provenance: values that more than half of the fits contain"},
    ),
    "fit_row_json": (
        UTF8,
        (),
        {
            "axes": ["result"],
            "description": "Changes of each fit's fit provenance to the defaults and the values its columns contain",
        },
    ),
    "effective_initial_parameters_nm_deg": _column(
        "<f8",
        (6,),
        component_units=list(CELL_UNITS),
        columns=list(CELL),
        description="Projected starting cell of the fit; NaN when not recorded",
    ),
    "effective_initial_rotation": _column(
        "<f8",
        (3, 3),
        axes=MATRIX,
        description="Starting canonical-cell rotation of the fit; NaN when not recorded",
    ),
    "optimality": _column(
        "<f8", description="First-order optimality of the reported fit; NaN when not recorded"
    ),
}
