"""The shipped scanner sequences' evaluations: their scan time, the values they read back and the RF they state."""

import copy
import dataclasses
import functools
import importlib.util
import inspect
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pypulseqpp as pp
import pytest
from _host import LIMITS, shipped_options, value_block

from pulserver import _plugins
from pulserver._zoo import ZOO_PAIRS
from pulserver._zoo._evaluation import (
    FIELD_PAIR,
    achieved,
    cartesian_2d,
    densest,
    rf_layout,
    rf_of_shots,
    rf_power,
    stack_prescans,
)
from pulserver._zoo._evaluation import arguments as app_arguments
from pulserver._zoo._fse import bounding_train
from pulserver._zoo._saturation import explicit_bands
from pulserver._zoo._slab import slab
from pulserver._zoo._user import LINE_SPACING, PLACED, SHARED
from pulserver.design import Protocol, RfLayout, StatedParam, load_plugin
from pulserver.host import call
from pulserver.host._limits import design_system
from pulserver.protocol import (
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    parse_rf_definitions,
    parse_rf_layout,
)

#: The limits the service designs under: the scanner's, less the design margin.
SYSTEM = design_system(LIMITS)
SHIPPED = sorted(path.stem for path in _plugins.SEQUENCES.glob("*.py"))
# The spin-echo sequences fix their flip angles; the others take one.
SPIN_ECHO = [name for name in SHIPPED if name.startswith(("se", "fse"))]
FLIPPED = [name for name in SHIPPED if name not in SPIN_ECHO]

# The layout integrates the squared magnitude of each unit-peak waveform with
# the trapezoidal rule over the sample times the listing carries;
# ``calc_rf_power`` interpolates the waveform linearly onto a 1 us grid and sums
# it. The two differ by a term of second order in the ratio of the sample
# spacing to the pulse duration, which is below 1e-4 for the shortest sinc pulse
# of the shipped sequences, the balanced SSFP's, and smaller for the others.
POWER_RTOL = 1e-3

# A protocol small enough to design in a moment, whose flip angle differs from
# the default and which changes the matrix, the number of interleaves or of
# echoes, whichever the sequence has; by wire name.
CHANGED = {
    "bssfp2d": {"flip": 30.0, "ny": 48},
    "bssfp3d": {"flip": 30.0, "ny": 32, "nslices": 8},
    "coronary_mra3d": {"flip": 60.0, "ny": 32, "nslices": 8},
    "inflow_mra3d": {"flip": 70.0, "ny": 32, "nslices": 8},
    "epi2d": {"flip": 60.0, "nx": 64, "ny": 32},
    "epi3d": {"flip": 60.0, "nx": 64, "ny": 32, "nslices": 8},
    "fse3d": {"nx": 64, "ny": 32, "nslices": 16, "etl": 16},
    "fse_pd3d": {"nx": 64, "ny": 32, "nslices": 16, "etl": 16},
    "gre2d": {"flip": 20.0, "nx": 64, "ny": 48},
    "gre3d": {"flip": 20.0, "nx": 64, "ny": 32, "nslices": 16},
    "gre_multiecho2d": {"flip": 20.0, "num_echoes": 2, "nx": 64, "ny": 48},
    "gre_multiecho3d": {
        "flip": 20.0,
        "num_echoes": 2,
        "nx": 64,
        "ny": 32,
        "nslices": 16,
    },
    "gre_propeller2d": {"flip": 20.0, "nx": 64},
    "gre_radial2d": {"flip": 20.0, "nx": 64},
    "gre_spiral2d": {"flip": 20.0, "nx": 64, "num_shots": 8},
    "gre_stack_of_blades3d": {"flip": 20.0, "nx": 64, "nslices": 8},
    "gre_stack_of_spirals3d": {"flip": 20.0, "nx": 64, "nslices": 8},
    "gre_stack_of_stars3d": {"flip": 20.0, "nx": 64, "nslices": 8},
    "mprage3d": {"flip": 12.0, "nx": 64, "ny": 32, "nslices": 16},
    "mprage_stack_of_spirals3d": {
        "flip": 20.0,
        "nx": 64,
        "nslices": 8,
        "num_shots": 8,
    },
    "mprage_stack_of_stars3d": {"flip": 20.0, "nx": 64, "nslices": 8},
    "se2d": {"nx": 64, "ny": 48},
    "se3d": {"nx": 64, "ny": 32, "nslices": 16},
    "se_epi_propeller2d": {"nx": 64, "etl": 8},
    "se_propeller2d": {"nx": 64},
    "se_radial2d": {"nx": 64},
    "se_spiral2d": {"nx": 64, "num_shots": 8},
    "se_stack_of_blades3d": {"nx": 64, "nslices": 8},
    "se_stack_of_spirals3d": {"nx": 64, "nslices": 8},
    "se_stack_of_stars3d": {"nx": 64, "nslices": 8},
    "zte3d": {"flip": 20.0, "nx": 64},
}
REQUESTS = (
    [pytest.param(name, {}, id=f"{name}-default") for name in SHIPPED]
    + [pytest.param(name, CHANGED[name], id=f"{name}-changed") for name in SHIPPED]
    # Bands the console places after the listing, which holds their pulse.
    + [
        pytest.param(name, {"exsat_mask": mask}, id=f"{name}-bands{mask}")
        for name in ("gre2d", "se2d")
        for mask in (1, 63)
    ]
)

#: The toggled sequences whose refocusing trains blochsim designs.
OPTIMIZED = ("fse3d+OPTIMIZED", "fse3d+DUAL_REGION")
#: The toggled sequences that design with blochsim: the optimized trains and a
#: shuffled fse3d, which plays the Busse train.
BLOCHSIM_DESIGNED = (*OPTIMIZED, "fse3d+SHUFFLING")
WITH_BLOCHSIM = pytest.mark.skipif(
    importlib.util.find_spec("blochsim") is None, reason="needs blochsim"
)
#: The shipped sequences whose refocusing angles a prescribed signal fixes,
#: with the argument that holds the largest. Their evaluation designs as
#: many pulses at that angle, which last as long, and states each train's
#: refocusing pulses at the RMS angle the solve gives but one at that angle
#: (:func:`_solved`).
PRESCRIBED = {
    "fse_pd3d": "pd_maximum_angle_deg",
    "fse_pd3d+PD_TARGET": "pd_target_maximum_angle_deg",
    "fse3d+SHUFFLING": "busse_maximum_angle_deg",
}

# The defaults, and prescriptions that change what the repetitions of a scan
# are counted from: slices in packets of unequal size at a requested TR or in
# one packet at the shortest, undersampling, partitions, shots, frames, blades,
# echo trains and inversion shots; by wire name.
SCANS = [pytest.param(name, {}, id=name) for name in SHIPPED] + [
    pytest.param(
        name,
        changes,
        id=f"{name}-{label}",
        marks=WITH_BLOCHSIM if name in BLOCHSIM_DESIGNED else (),
    )
    for name, label, changes in (
        ("bssfp2d", "slices", {"nslices": 3, "TR": 6000, "ny": 64}),
        ("bssfp2d", "frames", {"nslices": 2, "num_frames": 3, "ny": 32}),
        ("bssfp3d", "longer-tr", {"TR": 9000, "nslices": 8, "ny": 32}),
        ("bssfp3d", "undersampled", {"nslices": 12, "ny": 48, "Ry": 2, "Rz": 2}),
        ("epi2d", "undersampled", {"Ry": 2}),
        ("epi2d", "multiband", {"nslices": 6, "multiband": 2}),
        (
            "epi2d",
            "multiband-packets",
            {"nslices": 8, "multiband": 2, "TR": 900000, "num_shots": 2},
        ),
        (
            "fse3d+DUAL_REGION",
            "periphery",
            {
                "nslices": 16,
                "etl": 10,
                "nx": 64,
                "ny": 32,
                "TR": 1000000,
                "user12_value": 1500.0,
                "user13_value": 14,
            },
        ),
        (
            "fse3d+OPTIMIZED",
            "optimized",
            {"nslices": 16, "etl": 10, "nx": 64, "ny": 32, "flip": 120.0},
        ),
        (
            "fse3d+NAVIGATOR",
            "navigator",
            {"nslices": 16, "etl": 16, "nx": 64, "ny": 32},
        ),
        ("mprage3d+NAVIGATOR", "navigator", {"nslices": 16, "nx": 64, "ny": 32}),
        ("gre3d+WAVE", "wave", {"nslices": 24, "ny": 32, "Ry": 2, "Rz": 2}),
        (
            "gre_multiecho3d+WAVE",
            "wave",
            {"nslices": 24, "ny": 32, "Ry": 2, "Rz": 2, "num_echoes": 2},
        ),
        ("mprage3d+WAVE", "wave", {"nslices": 24, "nx": 64, "ny": 32, "Ry": 2}),
        (
            "fse3d+WAVE",
            "wave",
            {"nslices": 24, "nx": 64, "ny": 32, "etl": 16, "Ry": 2, "Rz": 2},
        ),
        ("gre_spiral2d+VARIABLE_DENSITY", "variable", {"user12_value": 3.0}),
        (
            "mprage_stack_of_spirals3d+VARIABLE_DENSITY",
            "variable",
            {"nslices": 16, "user12_value": 1.5},
        ),
        ("epi2d", "packets", {"nslices": 7, "TR": 900000, "Ry": 2, "num_shots": 2}),
        ("epi2d", "no-dummies", {"nslices": 2, "user0_value": 0, "num_frames": 2}),
        ("epi2d+NAVIGATOR", "navigator", {"nslices": 3, "Ry": 2}),
        ("epi3d+REFERENCE", "reference", {"nx": 64, "ny": 32, "nslices": 8}),
        ("epi2d", "frames", {"nslices": 12, "TR": 5000000, "num_frames": 3}),
        (
            "epi2d",
            "fmri",
            {
                "nslices": 12,
                "slice_thickness": 2.0,
                "Ry": 2,
                "multiband": 2,
                "num_shots": 3,
                "num_frames": 3,
                "user2_value": 0.75,
            },
        ),
        (
            "epi2d+GRE_CALIBRATION",
            "multiband",
            {"nslices": 6, "Ry": 2, "multiband": 2, "num_frames": 2},
        ),
        (
            "epi3d",
            "partial-fourier",
            {"nslices": 16, "Ry": 2, "num_shots": 2, "user2_value": 0.75},
        ),
        (
            "epi3d+GRE_CALIBRATION",
            "fmri",
            {"nslices": 16, "Ry": 2, "Rz": 2, "num_shots": 2, "num_frames": 2},
        ),
        (
            "epi2d",
            "multiband-reference",
            {
                "nslices": 12,
                "Ry": 2,
                "multiband": 4,
                "TR": 400000,
                "user2_value": 0.75,
            },
        ),
        ("epi2d", "shortest", {"nslices": 6, "TR": TRPreset.MINIMUM}),
        ("gre2d", "saturation", {"nslices": 3, "exsat_mask": 3, "exsat2_loc": 60.0}),
        (
            "se2d",
            "saturation",
            {"nslices": 3, "exsat_mask": 1, "exsat1_thickness": 30.0},
        ),
        (
            "epi3d",
            "undersampled",
            {"Ry": 2, "Rz": 2, "nx": 64, "ny": 64, "nslices": 16},
        ),
        (
            "epi3d",
            "shots",
            {"Ry": 3, "Rz": 2, "num_shots": 2, "nx": 64, "ny": 96, "nslices": 12},
        ),
        (
            "epi3d",
            "frames",
            {"num_frames": 3, "TR": 3000000, "nx": 64, "ny": 32, "nslices": 8},
        ),
        (
            "fse3d",
            "shortest",
            {
                "nslices": 16,
                "TE": TEPreset.MINIMUM,
                "TR": TRPreset.MINIMUM,
                "etl": 10,
                "nx": 64,
                "ny": 32,
            },
        ),
        (
            "fse3d",
            "undersampled",
            {"nslices": 24, "Ry": 2, "Rz": 2, "etl": 12, "nx": 64, "ny": 48},
        ),
        ("gre3d", "partitions", {"nslices": 16, "TR": 20000, "nx": 64, "ny": 32}),
        (
            "gre3d",
            "caipi",
            {"nslices": 16, "ny": 32, "Ry": 2, "Rz": 2, "user9_value": 1},
        ),
        ("bssfp3d", "phase-cycles", {"nslices": 8, "ny": 32, "user12_value": 2}),
        ("gre_stack_of_blades3d", "undersampled", {"nslices": 8, "Ry": 2}),
        ("gre_multiecho2d+BIPOLAR", "bipolar", {"num_echoes": 3}),
        (
            "gre_multiecho3d+BIPOLAR",
            "bipolar",
            {"nslices": 8, "ny": 32, "num_echoes": 3},
        ),
        (
            "gre_multiecho3d+POISSON",
            "poisson",
            # Poisson-disc views at ry * rz, partial Fourier and no readout
            # oversampling, as the 7 T session scanned it.
            {
                "num_echoes": 2,
                "nslices": 64,
                "ny": 96,
                "Ry": 2,
                "Rz": 4,
                "user3_value": 0.75,
                "user6_value": 1.0,
            },
        ),
        ("gre3d", "spsp", {"nslices": 16, "ny": 32, "excitation": "spsp"}),
        ("gre3d+CARTESIAN", "cartesian", {"nslices": 16, "ny": 32}),
        (
            "fse3d+SHUFFLING",
            "shuffling",
            {"nslices": 16, "etl": 10, "nx": 64, "ny": 32},
        ),
        (
            "mprage3d+SHUFFLING",
            "shuffling",
            {"nslices": 32, "nx": 64, "ny": 64, "Ry": 2},
        ),
        ("zte3d+SPIRAL", "spiral", {"nx": 64}),
        ("zte3d+MERIDIAN", "meridian", {"nx": 64}),
        (
            "gre_multiecho2d",
            "shortest",
            {"nslices": 9, "TR": TRPreset.MINIMUM, "num_echoes": 6, "ny": 48},
        ),
        (
            "gre_multiecho3d",
            "undersampled",
            {"nslices": 12, "Ry": 2, "Rz": 2, "num_echoes": 3, "nx": 64, "ny": 48},
        ),
        (
            "gre_propeller2d",
            "packets",
            {"nslices": 10, "TR": 40000, "nx": 64, "Ry": 2},
        ),
        ("gre_radial2d", "packets", {"nslices": 10, "TR": 40000, "nx": 64}),
        (
            "gre_stack_of_blades3d",
            "blades",
            {"nslices": 5, "TR": 12000, "nx": 100, "bandwidth": 62500.0},
        ),
        (
            "mprage3d",
            "shortest",
            {"nslices": 16, "TE": TEPreset.MINIMUM, "TR": TRPreset.MINIMUM, "ny": 32},
        ),
        (
            "mprage3d",
            "undersampled",
            {"nslices": 12, "Ry": 2, "Rz": 2, "prep_time": 600000, "nx": 64, "ny": 48},
        ),
        (
            "mprage_stack_of_spirals3d",
            "recovery",
            {"nslices": 9, "num_shots": 8, "TR": 2500000, "prep_time": 700000},
        ),
        (
            "mprage_stack_of_stars3d",
            "recovery",
            {"nslices": 9, "nx": 64, "TR": 3000000, "prep_time": 500000},
        ),
        (
            "mprage_stack_of_stars3d",
            "shortest",
            {"nslices": 8, "nx": 64, "TR": TRPreset.MINIMUM},
        ),
        ("se2d", "packets", {"nslices": 7, "TR": 60000, "Ry": 3}),
        (
            "se_epi_propeller2d",
            "passes",
            {"nslices": 7, "TR": 300000, "nx": 64, "etl": 8},
        ),
        ("se_propeller2d", "packets", {"nslices": 7, "TR": 60000, "Ry": 3}),
        ("se_spiral2d", "packets", {"nslices": 25, "TR": 300000, "num_shots": 8}),
        ("se_stack_of_blades3d", "blades", {"nslices": 5, "TR": 30000, "nx": 100}),
        (
            "se_stack_of_blades3d",
            "shortest",
            {"nslices": 8, "TR": TRPreset.MINIMUM, "nx": 64},
        ),
        (
            "se_stack_of_stars3d",
            "shortest",
            {"nslices": 8, "TR": TRPreset.MINIMUM, "nx": 64},
        ),
        ("zte3d", "undersampled", {"Ry": 4, "nx": 64}),
        ("zte3d", "longer", {"TR": 900, "Ry": 3, "nx": 48}),
    )
]

# Requested TRs shorter than one slice, partition, echo train or shot takes,
# and an EPI time series whose volume one TR cannot hold.
REJECTED = [
    pytest.param("bssfp3d", {"TR": 4000, "nslices": 8, "ny": 32}, id="bssfp3d-short"),
    pytest.param("epi2d", {"nslices": 5, "TR": 10000}, id="epi2d-short"),
    pytest.param(
        "epi2d", {"nslices": 12, "TR": 10000, "num_frames": 5}, id="epi2d-frames"
    ),
    pytest.param(
        "epi3d", {"nx": 64, "ny": 32, "nslices": 8, "TR": 100000}, id="epi3d-short"
    ),
    pytest.param(
        "fse3d",
        {"TR": 30000, "etl": 16, "nslices": 16, "nx": 64, "ny": 32},
        id="fse3d-short",
    ),
    pytest.param(
        "gre_multiecho3d",
        {"TR": 8000, "num_echoes": 8, "nslices": 16, "nx": 64, "ny": 32},
        id="gre_multiecho3d-short",
    ),
    pytest.param(
        "gre_propeller2d", {"nslices": 4, "TR": 3000}, id="gre_propeller2d-short"
    ),
    pytest.param("gre_radial2d", {"nslices": 4, "TR": 3000}, id="gre_radial2d-short"),
    pytest.param(
        "gre_stack_of_blades3d", {"TR": 3000}, id="gre_stack_of_blades3d-short"
    ),
    pytest.param(
        "mprage3d",
        {"TR": 500000, "nslices": 16, "nx": 64, "ny": 32},
        id="mprage3d-short",
    ),
    pytest.param(
        "mprage_stack_of_spirals3d",
        {"num_shots": 8, "TR": 500000},
        id="mprage_stack_of_spirals3d-short",
    ),
    pytest.param(
        "mprage_stack_of_stars3d",
        {"nx": 64, "TR": 1000000},
        id="mprage_stack_of_stars3d-short",
    ),
    pytest.param("se2d", {"nslices": 4, "TR": 12000}, id="se2d-short"),
    pytest.param(
        "se_epi_propeller2d", {"nslices": 4, "TR": 20000}, id="se_epi_propeller2d-short"
    ),
    pytest.param(
        "se_propeller2d", {"nslices": 4, "TR": 12000}, id="se_propeller2d-short"
    ),
    pytest.param(
        "se_stack_of_blades3d", {"TR": 10000}, id="se_stack_of_blades3d-short"
    ),
    pytest.param("zte3d", {"nx": 64, "TR": 300}, id="zte3d-short"),
]

# Many slices, lines, partitions, interleaves and echoes, at the shortest TR;
# by wire name.
LARGE = {
    "nx": 128,
    "ny": 128,
    "nslices": 32,
    "num_shots": 16,
    "num_echoes": 8,
    "TR": TRPreset.MINIMUM,
}

# The RF uses of one TR at the default protocol, in play order, where a TR is
# not one excitation followed, in a spin echo, by one refocusing pulse; by name.
TRAINS: dict[str, list[str]] = {
    # The FLEET calibration, its fat saturation before every shot, outweighs a
    # TR: its pulses as many as it plays in a TR, the strongest first.
    "epi2d": ["saturation"] * 3 + ["excitation"] * 3 + ["saturation"],
    "epi3d": ["excitation"] * 36,
    "fse3d": ["excitation"] + ["refocusing"] * 45,
    "fse_pd3d": ["excitation"] + ["refocusing"] * 51,
    "mprage3d": ["inversion"] + ["excitation"] * 256,
    "mprage_stack_of_spirals3d": ["inversion"] + ["excitation"] * 16,
    "mprage_stack_of_stars3d": ["inversion"] + ["excitation"] * 403,
    # One trigger period: T2 preparation, fat saturation, the catalyst ramp
    # and a segment of views.
    "coronary_mra3d": ["preparation", "refocusing", "refocusing", "preparation"]
    + ["saturation"]
    + ["excitation"] * 40,
    # One breath: slab inversion, fat saturation, ramp and segment.
    "inflow_mra3d": ["inversion", "saturation"] + ["excitation"] * 90,
}

#: Protocols at which the imaging train outweighs every prescan at its flip
#: angle and at twice it, by name; the others are tested at their listed
#: protocol. The FLEET calibration of the 2D EPI outweighs a TR of the listed
#: protocol, and a TR of a smaller matrix outweighs it.
FLIP_PROTOCOLS = {
    "epi2d": {"flip": 40.0, "nx": 64, "ny": 32},
    # A slab at the field pair's own voxel and sampling, so its pair plays
    # no more power than its TR.
    "epi3d": {"nx": 64, "ny": 64, "Ry": 1, "Rz": 1},
}

#: The layouts of the banded sequences with both their bands placed.
BANDED_TRAINS = {
    "gre2d": ["saturation"] * 2 + ["excitation"],
    "se2d": ["saturation"] * 2 + ["excitation", "refocusing"],
}

# The blocks in the last TR of a design whose last view outlasts the TR it
# states, by name. A zero echo time view is a block that holds its pulse and a
# block that reads; the last view of a shell reads until the gradient has
# slewed to zero, so the final TR seconds of the design hold no pulse.
LAST_TR_BLOCKS = {"zte3d": 2}


#: Shipped sequences loaded with options, by the name the scans below use.
TOGGLED = {
    "bssfp2d+RETROSPECTIVE": ("bssfp2d", {"retrospective": True}),
    "bssfp2d+GOLDEN": ("bssfp2d", {"ordering": "golden"}),
    "bssfp2d+INTERLEAVED": ("bssfp2d", {"ordering": "interleaved"}),
    "fse3d+OPTIMIZED": ("fse3d", {"refocusing": "optimized"}),
    "fse3d+DUAL_REGION": ("fse3d", {"refocusing": "dual_region"}),
    "fse3d+NAVIGATOR": ("fse3d", {"navigator": True}),
    "fse_pd3d+PD_TARGET": ("fse_pd3d", {"pd_target": True}),
    "mprage3d+NAVIGATOR": ("mprage3d", {"navigator": True}),
    "epi2d+NAVIGATOR": ("epi2d", {"navigator": True}),
    "epi3d+REFERENCE": ("epi3d", {"navigator": False}),
    "epi2d+GRE_CALIBRATION": ("epi2d", {"calibration": "gre"}),
    "epi3d+GRE_CALIBRATION": ("epi3d", {"calibration": "gre"}),
    "gre3d+WAVE": ("gre3d", {"wave": True}),
    "gre_multiecho3d+WAVE": ("gre_multiecho3d", {"wave": True}),
    "mprage3d+WAVE": ("mprage3d", {"wave": True}),
    "fse3d+WAVE": ("fse3d", {"wave": True}),
    "gre_spiral2d+VARIABLE_DENSITY": ("gre_spiral2d", {"variable_density": True}),
    "mprage_stack_of_spirals3d+VARIABLE_DENSITY": (
        "mprage_stack_of_spirals3d",
        {"variable_density": True},
    ),
    "gre_multiecho2d+BIPOLAR": ("gre_multiecho2d", {"flyback": False}),
    "gre_multiecho3d+BIPOLAR": ("gre_multiecho3d", {"flyback": False}),
    "gre_multiecho3d+POISSON": ("gre_multiecho3d", {"sampling": "poisson"}),
    "gre3d+CARTESIAN": ("gre3d", {"elliptical": False}),
    "fse3d+SHUFFLING": ("fse3d", {"ordering": "shuffling"}),
    "mprage3d+SHUFFLING": ("mprage3d", {"ordering": "shuffling"}),
    "zte3d+SPIRAL": ("zte3d", {"scheme": "spiral"}),
    "zte3d+MERIDIAN": ("zte3d", {"scheme": "meridian"}),
    "zte3d+GOLDEN": ("zte3d", {"ordering": "golden"}),
    "zte3d+RAGA": ("zte3d", {"ordering": "raga"}),
}


@pytest.fixture(scope="module")
def zoo():
    """The shipped scanner sequences by name, and those of ``TOGGLED`` loaded with their options."""
    plugins = {name: load_plugin(_plugins.SEQUENCES / f"{name}.py") for name in SHIPPED}
    for key, (name, options) in TOGGLED.items():
        if key in BLOCHSIM_DESIGNED and importlib.util.find_spec("blochsim") is None:
            continue
        plugins[key] = load_plugin(_plugins.SEQUENCES / f"{name}.py", options)
    return plugins


def _protocol(plugin, changes=None):
    """The protocol of ``plugin`` at its listed values, with the wire values ``changes``."""
    wire = {
        key: entry.value for key, entry in plugin.listing().items() if entry.editable
    }
    wire.update(changes or {})
    return Protocol.from_wire(plugin.protocol, wire, SYSTEM)


def _chain(designed):
    """The sequences an app returned, the main sequence last."""
    return [designed] if isinstance(designed, pp.Sequence) else list(designed)


def _main(plugin, protocol):
    """The main sequence of the chain ``plugin`` designs for ``protocol``."""
    return _chain(plugin.generate(SYSTEM, protocol))[-1]


def _prescans(plugin, protocol, name="calibration"):
    """The prescans named ``<scan>_<name>`` of the chain ``plugin`` designs for ``protocol``."""
    chain = _chain(plugin.generate(SYSTEM, protocol))
    return [
        sequence
        for sequence in chain[:-1]
        if str(sequence.definitions.get("Name", "")).endswith(f"_{name}")
    ]


def _repeating_prescans(plugin, protocol):
    """The prescans of the chain ``plugin`` designs for ``protocol`` that repeat at a TR of their own and that a layout of the TR states: its calibration and the volumes of its whole stack but the field pair."""
    chain = _chain(plugin.generate(SYSTEM, protocol))
    stem = chain[-1].definitions["Name"]
    pair = {f"{stem}_{name}" for name in FIELD_PAIR}
    stacks = [
        seq for seq in stack_prescans(chain) if seq.definitions["Name"] not in pair
    ]
    return [*_prescans(plugin, protocol), *stacks]


def _stated_power(designed, period, prescans):
    """The mean RF power in Hz² a layout of ``period`` states for a TR of power ``designed`` and the RF of ``prescans``: the strongest prescan's pulses, as many as it plays in the period rounded up, where it plays more beyond ``POWER_RTOL``."""
    layouts = [RfLayout.of(prescan, None) for prescan in prescans]
    strongest = max(layouts, key=rf_power, default=None)
    if strongest is None or rf_power(strongest) <= designed * (1 + POWER_RTOL):
        return designed
    played = len(strongest.instances.definition)
    count = int(np.ceil(period * played / strongest.period - 1e-9))
    energy = np.array(
        [
            _unit_energy(d.time, d.waveform) * d.peak_hz**2
            for d in strongest.instances.definitions
        ]
    )
    each = strongest.instances.amplitude**2 * energy[strongest.instances.definition]
    picked = np.sort(each)[::-1][np.arange(count) % played]
    return float(picked.sum() / period)


def _bounding(plugin, protocol, peak):
    """The main sequence of the scan whose trains play every pulse of ``protocol``'s at its angle ``peak``."""
    a = app_arguments(plugin, protocol)
    constant = protocol.arguments | bounding_train(a, a[peak])
    return _chain(plugin.app(SYSTEM, **constant))[-1]


def _solved(plugin, protocol, peak):
    """The layout and amplitudes of the strongest train of :func:`_bounding` with each refocusing pulse at the RMS angle of the design's train, but the second at ``peak``.

    The angles are the ``RefocusingFlipAngles`` of the design of
    ``protocol``, startup echoes among them.
    """
    angles = np.asarray(_main(plugin, protocol).definitions["RefocusingFlipAngles"])
    rms = np.sqrt(np.mean(angles**2))
    layout, amplitude = _strongest_train(_bounding(plugin, protocol, peak))
    instances = layout.instances
    refocusing = [
        i
        for i, d in enumerate(instances.definition)
        if instances.definitions[d].use == "refocusing"
    ]
    for i in refocusing[:1] + refocusing[2:]:
        amplitude[i] = rms / instances.definitions[instances.definition[i]].flip_deg
    stated = RfLayout(
        pp.RfInstances(instances.definitions, instances.definition, amplitude),
        layout.control,
        layout.period,
    )
    return stated, amplitude.copy()


def _excitations(sequence):
    """The number of excitation pulses ``sequence`` plays."""
    instances = sequence.rf_instances()
    uses = [definition.use for definition in instances.definitions]
    return sum(uses[number] == "excitation" for number in instances.definition)


def _unit_energy(time, waveform):
    """The integral of the squared magnitude of a unit-peak waveform over its channels, in s."""
    return float(sum(np.trapezoid(np.abs(channel) ** 2, time) for channel in waveform))


def _mean_power(period, amplitude, peak_hz, energy):
    """The RF power averaged over ``period``, in Hz²: the energy of the instances over the period.

    Each argument but ``period`` holds one entry per instance: ``amplitude``
    over ``peak_hz``, and the ``energy`` of the definition's unit-peak waveform.
    """
    played = np.asarray(amplitude) * np.asarray(peak_hz)
    return float(np.sum(played**2 * np.asarray(energy)) / period)


def _layout_power(layout):
    """The mean RF power in Hz² an RF layout states."""
    instances = layout.instances
    peak = np.array([definition.peak_hz for definition in instances.definitions])
    energy = np.array([_unit_energy(d.time, d.waveform) for d in instances.definitions])
    which = instances.definition
    return _mean_power(layout.period, instances.amplitude, peak[which], energy[which])


def _wire_power(listed, layout):
    """The mean RF power in Hz² of an RF layout read from the wire, over the definitions listed."""
    listed = sorted(listed, key=lambda record: record.index)
    assert [record.index for record in listed] == list(range(len(listed)))
    peak = np.array([record.peak_hz for record in listed])
    energy = np.array([_unit_energy(r.time, r.waveform) for r in listed])
    which = list(layout.definition)
    return _mean_power(layout.period, layout.amplitude, peak[which], energy[which])


def _period(main):
    """The period the RF of ``main`` repeats in: its trigger period if it waits for a trigger, its ``TR`` otherwise."""
    definitions = main.definitions
    return definitions.get("TriggerPeriod", definitions["TR"])[0]


def _first_segment(main):
    """The blocks of ``main`` from its first trigger to its second, with its trigger period as their ``TR``."""
    blocks = [main.get_block(i) for i in range(1, len(main.block_events) + 1)]
    triggered = [i for i, block in enumerate(blocks) if getattr(block, "trig", None)]
    segment = pp.Sequence(main.system)
    for block in blocks[triggered[0] : triggered[1]]:
        segment.add_block(block)
    segment.set_definition("TR", _period(main))
    return segment


def _last_tr_power(main, blocks=None):
    """The RF energy of the last TR of ``main``, over its ``TR``, in Hz².

    The last TR is the last ``blocks`` blocks, or those that end within a
    ``TR`` of the end. A triggered scan repeats its first segment, which plays
    every view of a segment, over its trigger period.
    """
    if "TriggerPeriod" in main.definitions:
        segment = _first_segment(main)
        return segment.calc_rf_power()[3] / _period(main)
    tr = main.definitions["TR"][0]
    ends = np.cumsum(main.libraries().block_durations)
    first = (
        ends.size - blocks + 1
        if blocks
        else int(np.flatnonzero(ends > ends[-1] - tr)[0]) + 1
    )
    return main.calc_rf_power(block_range=(first, ends.size))[3] / tr


def _played_peak(layout):
    """The peak RF amplitude in Hz each instance of a layout plays."""
    instances = layout.instances
    peak = np.array([definition.peak_hz for definition in instances.definitions])
    return instances.amplitude * peak[instances.definition]


def _reply(command, name, **asked):
    status, reply = call(command, plugins=[], plugin=name, limits=LIMITS, **asked)
    assert status == 0, reply
    return reply


def test_flip_entries_bind_excitation_or_explicit_refocusing_controls(
    zoo,
):
    assert FLIPPED
    assert SPIN_ECHO
    assert {name for name in SHIPPED if UIParam.FLIP in zoo[name].protocol} == {
        *FLIPPED,
        "fse_pd3d",
    }


@pytest.mark.parametrize("name", SHIPPED)
def test_a_zoo_sequence_has_a_flip_entry_exactly_where_its_function_takes_a_flip_angle(
    zoo, name
):
    plugin = zoo[name]
    app = plugin.app
    function = app.func if isinstance(app, functools.partial) else app

    argument = "pd_maximum_angle_deg" if name == "fse_pd3d" else "flip_angle_deg"
    takes_flip = argument in inspect.signature(function).parameters

    assert (UIParam.FLIP in plugin.protocol) == takes_flip
    if takes_flip:
        assert plugin.protocol[UIParam.FLIP].argument == argument


@pytest.mark.parametrize(("name", "changes"), SCANS)
def test_an_evaluation_states_the_values_and_the_scan_time_of_the_design(
    zoo, name, changes
):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    chain = _chain(plugin.generate(SYSTEM, protocol))

    expected = protocol.replace(achieved(plugin, chain[-1]))
    assert evaluation.protocol.to_wire() == expected.to_wire()
    if "TriggerPeriod" in chain[-1].definitions:
        # A segment waits for its trigger after it ends: the scan lasts a
        # trigger period per segment however long the segment plays.
        definitions = chain[-1].definitions
        segments, period = (
            definitions["NumSegments"][0],
            definitions["TriggerPeriod"][0],
        )
        assert definitions["SegmentDuration"][0] <= period
        assert evaluation.duration == pytest.approx(segments * period)
        return
    # The delay closing a TR is rounded up to the block raster, so each TR the
    # design plays lasts the TR it states or one raster more.
    played = sum(sequence.duration()[0] for sequence in chain)
    rounding = SYSTEM.block_duration_raster * sum(map(_excitations, chain))
    assert abs(evaluation.duration - played) <= rounding + 1e-9


def _strongest_train(main):
    """Return the layout and amplitudes of the train of ``main`` playing the most RF power."""
    instances = main.rf_instances()
    uses = [instances.definitions[n].use for n in instances.definition]
    pulses = np.flatnonzero(main.libraries().blocks[:, 0])
    ends = np.cumsum(main.libraries().block_durations)
    firsts = [i for i, use in enumerate(uses) if use == "excitation"]
    best = None
    for k, first in enumerate(firsts):
        last = firsts[k + 1] if k + 1 < len(firsts) else len(uses)
        begin = pulses[first]
        stop = pulses[last] if last < len(uses) else ends.size
        duration = ends[stop - 1] - (ends[begin - 1] if begin else 0.0)
        power = main.calc_rf_power(block_range=(begin + 1, stop))[3] / duration
        if best is None or power > best[0]:
            best = (power, first, last, duration)
    _, first, last, duration = best
    played = np.flatnonzero(instances.amplitude[first:last] != 0.0) + first
    layout = RfLayout(
        pp.RfInstances(
            instances.definitions,
            instances.definition[played],
            instances.amplitude[played],
        ),
        tuple(None for _ in played),
        float(duration),
    )
    return layout, layout.instances.amplitude.copy()


@pytest.mark.parametrize(("name", "changes"), SCANS)
def test_an_evaluation_states_as_its_layout_a_regular_tr_of_the_design(
    zoo, name, changes
):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)

    layout = plugin.evaluate(SYSTEM, protocol).rf_layout

    if name in OPTIMIZED:
        # The layout plays the train at a constant refocusing angle.
        main = _chain(
            plugin.app(SYSTEM, **(protocol.arguments | {"flip_modulation": "constant"}))
        )[-1]
    elif name in PRESCRIBED:
        # The layout plays the train at its largest angle, its refocusing
        # pulses then at the RMS angle of the solved train.
        main = _bounding(plugin, protocol, PRESCRIBED[name])
    else:
        main = _main(plugin, protocol)
    if "TriggerPeriod" in main.definitions:
        main = _first_segment(main)
    # The first TR holds the largest packet of slices; a balanced steady state
    # opens with its half-angle pulse, so its last TR is the regular one.
    balanced = name.startswith("bssfp")
    start = main.duration()[0] - main.definitions["TR"][0] if balanced else 0
    # An optimized refocusing train is designed around its flip angle rather
    # than scaled by it.
    scaled = UIParam.FLIP in plugin.protocol and not name.startswith("fse")
    banded = UIParam.EXSAT_MASK in plugin.protocol or UIParam.FAT_SAT in plugin.protocol
    expected = rf_layout(main, scaled, start=start, banded=banded)
    # A calibration that plays more RF power than a TR is stated in its place.
    expected = densest(
        expected,
        *(
            RfLayout.of(prescan, None)
            for prescan in _repeating_prescans(plugin, protocol)
        ),
    )
    amplitude = expected.instances.amplitude.copy()
    if name in OPTIMIZED:
        # The layout is the train of the largest RF power, its pulses past its
        # own length, at zero amplitude, left out.
        expected, amplitude = _strongest_train(main)
    elif name in PRESCRIBED:
        expected, amplitude = _solved(plugin, protocol, PRESCRIBED[name])
    definition = layout.instances.definition.tolist()
    played = layout.instances.amplitude
    control = layout.control
    assert layout.period == pytest.approx(expected.period, rel=1e-12)
    assert definition == expected.instances.definition.tolist()
    assert control == expected.control
    assert played == pytest.approx(amplitude, rel=1e-9)
    definitions = layout.instances.definitions
    assert [d.use for d in definitions] == [
        d.use for d in expected.instances.definitions
    ]
    assert [d.peak_hz for d in definitions] == pytest.approx(
        [d.peak_hz for d in expected.instances.definitions], rel=1e-9
    )


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        ("mprage_stack_of_spirals3d", {"nslices": 16, "num_shots": 8}),
        ("mprage_stack_of_stars3d", {"nslices": 16, "nx": 64}),
    ],
)
def test_an_inversion_train_evaluation_counts_the_shots_and_excitations_of_an_undersampled_scan(
    zoo, monkeypatch, name, changes
):
    plugin = zoo[name]
    monkeypatch.setattr(
        plugin,
        "app",
        functools.partial(
            plugin.app, ry=2, rz=2, n_acs_z=4, partial_fourier_z=0.875, n_dummy=2
        ),
    )
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)

    main = _main(plugin, protocol)
    expected = rf_layout(main, scaled=True)
    rounding = SYSTEM.block_duration_raster * _excitations(main)
    assert abs(evaluation.duration - main.duration()[0]) <= rounding + 1e-9
    assert evaluation.protocol.to_wire() == (
        protocol.replace(achieved(plugin, main)).to_wire()
    )
    assert evaluation.rf_layout.period == pytest.approx(expected.period, rel=1e-12)
    assert evaluation.rf_layout.instances.definition.tolist() == (
        expected.instances.definition.tolist()
    )
    assert len(expected.instances.definition) > 2


@pytest.mark.parametrize(("name", "changes"), REJECTED)
def test_an_evaluation_rejects_a_tr_the_design_rejects(zoo, name, changes):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)

    with pytest.raises(ValueError, match="TR"):
        plugin.generate(SYSTEM, protocol)
    with pytest.raises(ValueError, match="TR"):
        plugin.evaluate(SYSTEM, protocol)


# Arguments of the stack-of-blades functions that no entry binds, set on the
# function: the blades, partitions and dummies they leave out or add.
BLADES = {
    "shipped": {},
    "fewer-blades": {"ry": 3, "blade_width": 12, "n_dummy": 5},
    "undersampled-partitions": {"rz": 2, "n_acs_z": 4, "partial_fourier_z": 0.8},
    "both": {"ry": 2, "rz": 3, "n_acs_z": 6, "blade_width": 8, "n_dummy": 1},
}


@pytest.mark.parametrize("name", ["gre_stack_of_blades3d", "se_stack_of_blades3d"])
@pytest.mark.parametrize("bound", BLADES.values(), ids=BLADES)
def test_a_stack_of_blades_evaluation_plays_every_repetition_of_the_design(
    zoo, name, bound, monkeypatch
):
    plugin = zoo[name]
    monkeypatch.setattr(plugin, "app", functools.partial(plugin.app, **bound))
    protocol = _protocol(plugin, {"nx": 64, "nslices": 12})

    evaluation = plugin.evaluate(SYSTEM, protocol)

    # Every repetition plays the same blocks, so the durations agree to
    # round-off; the raster per excitation the other scans allow would admit a
    # repetition more or fewer.
    designed = plugin.app(SYSTEM, **protocol.arguments)
    assert evaluation.duration == pytest.approx(designed.duration()[0], rel=1e-9)


@pytest.mark.parametrize("name", SHIPPED)
def test_a_zoo_evaluation_designs_a_few_trs_however_large_the_prescription(
    zoo, name, monkeypatch
):
    plugin = zoo[name]
    app = plugin.app
    designed, built = [], []

    @functools.wraps(app)
    def recording(system, **arguments):
        designed.append(app(system, **arguments))
        return designed[-1]

    initialise = pp.Sequence.__init__

    def recording_init(self, *args, **kwargs):
        initialise(self, *args, **kwargs)
        built.append(self)

    changes = {key: value for key, value in LARGE.items() if key in plugin.protocol}
    protocol = _protocol(plugin, changes)
    monkeypatch.setattr(plugin, "app", recording)
    monkeypatch.setattr(pp.Sequence, "__init__", recording_init)
    plugin.evaluate(SYSTEM, protocol)

    # An evaluation designs through the app twice at most, each time the
    # centre and edge views at most, three lines by three, or builds the
    # modules of a repetition itself, two excitations at most, and a
    # calibration over its two outermost partitions, each shot in each
    # phase-encode polarity.
    assert len(designed) <= 2
    for chain in designed:
        main = _chain(chain)[-1]
        if "TriggerPeriod" in main.definitions:
            # ... or one segment of the centre and edge views after its ramp.
            assert main.definitions["NumSegments"][0] == 1
            ramp = main.definitions["CatalystRamp"][0]
            assert _excitations(main) <= ramp + 45
            continue
        tr = main.definitions["TR"][0]
        rounding = SYSTEM.block_duration_raster * _excitations(main)
        # ... or a readout in eight directions, up to fifteen where their
        # count does not divide by eight, at three partitions.
        assert main.duration()[0] <= 45 * tr + rounding
    if not designed:
        assert built
        calibration = 1 + 2 * 2 * LARGE["num_shots"]
        assert max(map(_excitations, built)) <= max(2, calibration)


#: Prescriptions that lengthen a scan, by slices or partitions and by frames,
#: and the same twice as long; by wire name.
LONGER = ({"nslices": 8, "num_frames": 2}, {"nslices": 32, "num_frames": 40})


@pytest.mark.parametrize("name", SHIPPED)
def test_a_zoo_evaluation_builds_as_many_blocks_whatever_the_slices_and_frames(
    zoo, name, monkeypatch
):
    plugin = zoo[name]
    built = []
    initialise = pp.Sequence.__init__

    def recording_init(self, *args, **kwargs):
        initialise(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(pp.Sequence, "__init__", recording_init)

    def blocks(changes):
        built.clear()
        plugin.evaluate(
            SYSTEM,
            _protocol(
                plugin, {k: v for k, v in changes.items() if k in plugin.protocol}
            ),
        )
        return sum(sequence.num_blocks for sequence in built)

    # A console evaluates every edit of a protocol: the evaluation designs a
    # repetition, never the scan, so a scan four times the slices and twenty
    # times the frames costs it no more than the few blocks by which the
    # edge views of more partitions differ.
    assert blocks(LONGER[1]) <= blocks(LONGER[0]) + 16


@pytest.mark.parametrize("name", SHIPPED)
def test_resolving_a_resolved_zoo_protocol_changes_nothing(zoo, name):
    plugin = zoo[name]
    listing = plugin.listing()
    shortest = {
        key: preset
        for key, preset in (
            (UIParam.TE, TEPreset.MINIMUM),
            (UIParam.TR, TRPreset.MINIMUM),
        )
        if key in listing and preset in listing[key].options
    }

    first = plugin.validate(SYSTEM, shortest)

    assert first.valid, first.info
    # The note may say why a value asked for was not reached, which the
    # resolved protocol no longer asks for.
    assert dataclasses.replace(
        plugin.validate(SYSTEM, first.values), info=""
    ) == dataclasses.replace(first, info="")


@pytest.mark.parametrize("name", SHIPPED)
def test_each_zoo_layout_plays_the_rf_power_of_the_last_tr_of_the_design(zoo, name):
    plugin = zoo[name]
    protocol = _protocol(plugin)

    layout = plugin.evaluate(SYSTEM, protocol).rf_layout

    main = _main(plugin, protocol)
    designed = _last_tr_power(main, LAST_TR_BLOCKS.get(name))
    if name in PRESCRIBED:
        # The train at the RMS angle of the train the design solves for, one
        # pulse at its largest, plays at least the power of that train.
        assert _layout_power(layout) >= designed
        designed = _layout_power(_solved(plugin, protocol, PRESCRIBED[name])[0])
    stated = _stated_power(
        designed, main.definitions["TR"][0], _repeating_prescans(plugin, protocol)
    )
    assert _layout_power(layout) == pytest.approx(stated, rel=POWER_RTOL)


@pytest.mark.parametrize("name", SHIPPED)
def test_each_zoo_layout_is_one_tr_of_an_excitation_and_a_spin_echo_refocusing_pulse(
    zoo, name
):
    plugin = zoo[name]
    protocol = _protocol(plugin)

    layout = plugin.evaluate(SYSTEM, protocol).rf_layout

    instances = layout.instances
    uses = [instances.definitions[number].use for number in instances.definition]
    main = _main(plugin, protocol)
    assert layout.period == pytest.approx(_period(main), rel=1e-12)
    designed = _last_tr_power(main, LAST_TR_BLOCKS.get(name))
    if (
        _stated_power(designed, layout.period, _repeating_prescans(plugin, protocol))
        > designed
    ):
        # A prescan plays more power than a TR, and the layout states its
        # strongest pulses (test_an_epi_layout_plays_the_rf_power_of_its_strongest_prescan).
        return
    single = ["excitation", "refocusing"] if name in SPIN_ECHO else ["excitation"]
    assert uses == TRAINS.get(name, single)


@pytest.mark.parametrize("name", sorted(BANDED_TRAINS))
def test_a_placed_band_is_in_the_layout_before_the_excitation(zoo, name):
    plugin = zoo[name]
    layout = plugin.evaluate(SYSTEM, _protocol(plugin, {"exsat_mask": 3})).rf_layout

    instances = layout.instances
    uses = [instances.definitions[number].use for number in instances.definition]
    assert uses == BANDED_TRAINS[name]


@pytest.mark.parametrize("name", FLIPPED)
def test_changing_the_flip_angle_scales_exactly_the_instances_a_zoo_layout_marks(
    zoo, name
):
    plugin = zoo[name]
    listed = plugin.listing()[UIParam.FLIP]
    changes = FLIP_PROTOCOLS.get(name, {})
    value = changes.get(UIParam.FLIP, listed.value)
    # Raising the flip angle keeps the imaging train the densest: a calibration
    # played at its own fixed flip angle can outweigh a lowered one.
    factor = 2.0 if 2.0 * value <= listed.range_max else 0.5
    flip = factor * value

    before = plugin.evaluate(SYSTEM, _protocol(plugin, changes)).rf_layout
    after = plugin.evaluate(
        SYSTEM, _protocol(plugin, changes | {UIParam.FLIP: flip})
    ).rf_layout

    assert after.control == before.control
    assert after.instances.definition.tolist() == before.instances.definition.tolist()
    played = _played_peak(before)
    assert (played > 0).all()
    ratio = _played_peak(after) / played
    marked = np.array([control == UIParam.FLIP for control in before.control])
    assert marked.any()
    assert ratio[marked] == pytest.approx(factor, rel=1e-9)
    assert ratio[~marked] == pytest.approx(1.0, rel=1e-9)


@WITH_BLOCHSIM
def test_a_shuffled_fse_states_the_layout_of_the_radial_order_at_its_default_protocol(
    zoo,
):
    shuffled = zoo["fse3d+SHUFFLING"]
    radial = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": "busse"})

    layout = shuffled.evaluate(SYSTEM, _protocol(shuffled)).rf_layout
    expected = radial.evaluate(SYSTEM, _protocol(radial)).rf_layout

    assert layout.instances.definition.tolist() == (
        expected.instances.definition.tolist()
    )
    assert layout.instances.amplitude.tolist() == expected.instances.amplitude.tolist()
    assert layout.period == expected.period


@pytest.mark.parametrize(
    ("name", "changes"),
    [
        pytest.param(
            "fse3d+SHUFFLING",
            {"nslices": 32, "etl": 10, "nx": 64, "ny": 64, "Ry": 2, "Rz": 2},
            id="fse3d",
            marks=WITH_BLOCHSIM,
        ),
        pytest.param(
            "mprage3d+SHUFFLING",
            {"nslices": 48, "nx": 64, "ny": 96, "Ry": 2, "Rz": 2},
            id="mprage3d",
        ),
    ],
)
def test_an_undersampled_shuffled_scan_states_the_scan_time_of_its_draw(
    zoo, name, changes
):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    chain = _chain(plugin.generate(SYSTEM, protocol))
    played = sum(sequence.duration()[0] for sequence in chain)

    # Every train holds the same number of views, so the draw's trains are
    # counted without drawing it.
    rounding = SYSTEM.block_duration_raster * sum(map(_excitations, chain))
    assert abs(evaluation.duration - played) <= rounding + 1e-9


#: Lists and evaluates the shipped 3D fast spin echo at an option, then names
#: the trains it designs.
LIST_AND_EVALUATE = """
import sys
from pulserver import _plugins
from pulserver.design import load_plugin
from pulserver.host._limits import design_system
plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": sys.argv[1]})
plugin.listing()
assert plugin.validate(design_system(dict(LIMITS)), {}).valid
print(plugin.app.keywords.get("flip_modulation"))
"""


@WITH_BLOCHSIM
@pytest.mark.parametrize("refocusing", ["optimized", "dual_region"])
def test_listing_and_evaluating_an_fse_with_designed_trains_imports_no_torch(
    tmp_path, refocusing
):
    """Only generating designs a train: torch, which blochsim imports, is imported then."""
    (tmp_path / "torch.py").write_text("raise SystemExit('torch imported')\n")
    probe = f"LIMITS = {LIMITS!r}\n{LIST_AND_EVALUATE}"
    found = subprocess.run(
        [sys.executable, "-c", probe, refocusing],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        check=False,
    )
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "optimized"


@WITH_BLOCHSIM
def test_a_dual_region_fse_layout_plays_at_least_the_rf_power_of_every_train(zoo):
    plugin = zoo["fse3d+DUAL_REGION"]
    protocol = _protocol(
        plugin,
        {
            "nslices": 16,
            "etl": 10,
            "nx": 64,
            "ny": 32,
            "TR": 1000000,
            "user12_value": 300.0,
            "user13_value": 20,
            "flip": 180.0,
        },
    )

    layout = plugin.evaluate(SYSTEM, protocol).rf_layout
    main = _main(plugin, protocol)

    instances = main.rf_instances()
    uses = [instances.definitions[number].use for number in instances.definition]
    pulses = np.flatnonzero(main.libraries().blocks[:, 0])
    starts = [
        int(block)
        for block, use in zip(pulses, uses, strict=True)
        if use == "excitation"
    ]
    ends = np.cumsum(main.libraries().block_durations)
    for first, last in zip(starts, [*starts[1:], ends.size], strict=True):
        duration = ends[last - 1] - (ends[first - 1] if first else 0.0)
        power = main.calc_rf_power(block_range=(first + 1, last))[3] / duration
        assert _layout_power(layout) >= power


@pytest.mark.parametrize("name", SPIN_ECHO)
def test_a_zoo_sequence_without_a_flip_entry_marks_no_instance(zoo, name):
    plugin = zoo[name]

    layout = plugin.evaluate(SYSTEM, _protocol(plugin)).rf_layout

    assert set(layout.control) == {None}


@pytest.mark.parametrize(("name", "changes"), REQUESTS)
def test_the_listed_definitions_and_the_validated_layout_play_the_rf_power_of_the_design(
    zoo, name, changes
):
    listing = _reply("list", name, rf_definitions=True)
    validated = _reply("validate", name, block=value_block(changes), rf_layout=True)

    assert validated.startswith("VALID"), validated
    listed = parse_rf_definitions(listing)
    layout = parse_rf_layout(validated)

    assert set(layout.definition) <= {record.index for record in listed}
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)
    main = _main(plugin, protocol)
    designed = _last_tr_power(main, LAST_TR_BLOCKS.get(name))
    if name in PRESCRIBED:
        assert _wire_power(listed, layout) >= designed
        designed = _layout_power(_solved(plugin, protocol, PRESCRIBED[name])[0])
    stated = _stated_power(
        designed, main.definitions["TR"][0], _repeating_prescans(plugin, protocol)
    )
    assert _wire_power(listed, layout) == pytest.approx(stated, rel=POWER_RTOL)


@pytest.mark.parametrize("name", ["fse3d+NAVIGATOR", "mprage3d+NAVIGATOR"])
def test_a_sequence_with_navigators_asks_for_motion_correction(zoo, name):
    plugin = zoo[name]
    protocol = _protocol(plugin, {"nslices": 16, "nx": 64, "ny": 32})

    main = _main(plugin, protocol)

    assert main.definitions["EnablePmc"][0] == 1
    assert ZOO_PAIRS[TOGGLED[name][0]] == "pmc"


def _turned(changes, rotation, offset_mm):
    from pulserver.protocol import FOV_OFFSET, FOV_ROTATION

    return {
        **changes,
        **dict(zip(FOV_ROTATION, np.asarray(rotation).ravel(), strict=True)),
        **dict(zip(FOV_OFFSET, offset_mm, strict=True)),
    }


def test_the_console_bands_reach_the_sequence_function_as_placed_in_the_physical_frame():
    def app(
        *,
        sat1_normal_x=0.0,
        sat1_normal_y=0.0,
        sat1_normal_z=0.0,
        sat1_position=0.0,
        sat1_thickness=0.0,
        n_x=64,
    ):
        return locals()

    banded = explicit_bands(app, 1)
    received = banded(
        exsat1_normal_x=0.0,
        exsat1_normal_y=0.6,
        exsat1_normal_z=0.8,
        exsat1_loc=-0.03,
        exsat1_thickness=0.02,
        exsat_mask=1,
        n_x=32,
    )

    assert "sat1_position" not in inspect.signature(banded).parameters
    assert received == {
        "sat1_normal_x": 0.0,
        "sat1_normal_y": 0.6,
        "sat1_normal_z": 0.8,
        "sat1_position": -0.03,
        "sat1_thickness": 0.02,
        "n_x": 32,
    }


BANDED = ["gre2d", "se2d"]


@pytest.mark.parametrize("name", BANDED)
def test_a_banded_sequence_offers_its_bands_none_of_them_placed(name, zoo):
    listing = zoo[name].listing()

    assert listing[UIParam.EXSAT_MASK].value == 0
    assert listing[UIParam.EXSAT_MASK].editable
    assert listing[UIParam.EXSAT_MASK].range_max == 63
    assert all(UIParam.exsat_loc(n) in listing for n in range(1, 7))


@pytest.mark.parametrize("name", BANDED)
def test_a_banded_sequence_lists_its_band_pulse_after_the_others(name):
    listed = parse_rf_definitions(_reply("list", name, rf_definitions=True))

    unbanded = ["excitation", "refocusing"] if name in SPIN_ECHO else ["excitation"]
    assert [record.use for record in listed] == [*unbanded, "saturation"]


@pytest.mark.parametrize("name", BANDED)
def test_only_the_bands_the_operator_places_are_played(name, zoo):
    plugin = zoo[name]
    played = {
        mask: len(_saturations(_main(plugin, _protocol(plugin, {"exsat_mask": mask}))))
        for mask in (0, 2, 3, 63)
    }

    assert played[0] == 0
    assert played[3] == 2 * played[2] > 0
    assert played[63] == 6 * played[2]


@pytest.mark.parametrize("name", BANDED)
def test_a_band_placed_past_those_offered_is_refused(name, zoo):
    plugin = zoo[name]
    validation = plugin.validate(SYSTEM, {UIParam.EXSAT_MASK: 64})

    assert not validation.valid
    assert "band 6" in validation.info


def _saturations(seq):
    return [
        seq.get_block(index).rf
        for index in seq.block_events
        if (rf := seq.get_block(index).rf) is not None and rf.use == "saturation"
    ]


@pytest.mark.parametrize("name", BANDED)
def test_every_band_is_played_before_every_excitation_exempt_from_the_prescription(
    name, zoo
):
    plugin = zoo[name]
    request = {
        "nx": 64,
        "ny": 32,
        "exsat_mask": 3,
        "exsat2_normal_x": 0.0,
        "exsat2_normal_y": 1.0,
        "exsat2_normal_z": 0.0,
        "exsat2_loc": 30.0,
        "exsat2_thickness": 20.0,
    }
    main = _main(plugin, _protocol(plugin, request))
    pulses = [
        index
        for index in main.block_events
        if (rf := main.get_block(index).rf) is not None and rf.use == "saturation"
    ]
    exempt = {
        (label.label, int(label.value))
        for index in pulses
        for label in main.get_block(index).label or ()
    }

    assert len(pulses) == 2 * _excitations(main)
    # A 3 ms sinc of time-bandwidth 4 over 20 mm, centred 30 mm along y.
    assert main.get_block(pulses[1]).rf.freq_offset == pytest.approx(
        4.0 / (3e-3 * 20e-3) * 30e-3, rel=1e-6
    )
    assert {("NOPOS", 1), ("NOROT", 1)} <= exempt


def test_the_3d_epi_excites_water_alone(zoo):
    plugin = zoo["epi3d"]
    main = _main(plugin, _protocol(plugin, {"nx": 64, "ny": 64, "nslices": 16}))

    assert main.definitions["Excitation"] == "spsp"


#: EPI protocols whose FLEET calibration plays more RF power than a TR (a
#: slice a long TR apart, a 3D TR of a few long shots), by name. A multiband
#: pulse plays several bands' power, so its TR is the longer.
CALIBRATED = [
    pytest.param("epi2d", {"Ry": 3, "nslices": 1, "TR": 3000000}, id="epi2d"),
    pytest.param(
        "epi2d",
        {"multiband": 2, "nslices": 2, "TR": 9000000, "FatSat": False},
        id="epi2d-multiband",
    ),
    pytest.param(
        "epi3d",
        {"Ry": 2, "Rz": 2, "nx": 64, "ny": 64, "nslices": 16, "TR": 3000000},
        id="epi3d",
    ),
]


def _wire_block(changes):
    """The value block of the wire values ``changes``, a bool as the wire writes it."""
    return value_block(
        {k: str(v).lower() if isinstance(v, bool) else v for k, v in changes.items()}
    )


@pytest.mark.parametrize(("name", "changes"), CALIBRATED)
def test_an_epi_layout_plays_the_rf_power_of_its_strongest_prescan(zoo, name, changes):
    listed = parse_rf_definitions(_reply("list", name, rf_definitions=True))
    validated = _reply("validate", name, block=_wire_block(changes), rf_layout=True)
    assert validated.startswith("VALID"), validated
    layout = parse_rf_layout(validated)
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)
    prescan = max(
        _repeating_prescans(plugin, protocol),
        key=lambda seq: seq.calc_rf_power()[3] / seq.duration()[0],
    )
    rate = len(prescan.rf_instances().definition) / prescan.duration()[0]
    own = prescan.calc_rf_power()[3] / prescan.duration()[0]

    # The prescan's pulses over the period, rounded up to a whole pulse, its
    # strongest first: at least the prescan's power at every TR.
    count = len(layout.definition)
    assert own > _last_tr_power(_main(plugin, protocol))
    assert count == np.ceil(layout.period * rate)
    assert _wire_power(listed, layout) == pytest.approx(
        _stated_power(0.0, layout.period, [prescan]), rel=POWER_RTOL
    )
    assert _wire_power(listed, layout) >= own * (1 - POWER_RTOL)
    assert set(layout.control) == {None}
    instances = prescan.rf_instances()
    assert {listed[number].use for number in layout.definition} == {
        instances.definitions[number].use for number in instances.definition
    }


@pytest.mark.parametrize("fat_saturation", [True, False])
def test_the_2d_epi_states_its_excitation_by_the_number_the_listing_gives_it(
    fat_saturation,
):
    listed = parse_rf_definitions(_reply("list", "epi2d", rf_definitions=True))
    validated = _reply(
        "validate",
        "epi2d",
        block=_wire_block({"FatSat": fat_saturation, "nx": 64, "ny": 64}),
        rf_layout=True,
    )
    layout = parse_rf_layout(validated)

    uses = [listed[number].use for number in layout.definition]
    assert uses == ["saturation", "excitation"] if fat_saturation else ["excitation"]


def test_the_2d_epi_saturates_fat_and_plays_no_band(zoo):
    plugin = zoo["epi2d"]
    *_, main = plugin.generate(SYSTEM, _protocol(plugin, {"nx": 64, "ny": 64}))

    assert UIParam.EXSAT_MASK not in plugin.protocol
    assert plugin.listing()[UIParam.FAT_SAT].value is True
    assert len(_saturations(main)) > 0
    assert all(rf.freq_ppm != 0.0 for rf in _saturations(main))


@pytest.mark.parametrize(
    ("name", "changes", "volumes"),
    [
        ("epi2d", {"nx": 32, "ny": 32, "nslices": 2, "user0_value": 2}, 2 + 3),
        ("epi3d", {"nx": 32, "ny": 32, "nslices": 8, "user0_value": 1}, 1 + 3),
    ],
)
def test_the_ttl_control_marks_every_volume_with_a_digital_output(
    name, changes, volumes, zoo
):
    """user35 at 1 plays one output at the start of every volume of the time series, dummy volumes included; at 0, the default, none."""
    plugin = zoo[name]
    changes |= {"num_frames": 3}

    def outputs(on):
        protocol = _protocol(plugin, changes | {"user35_value": on})
        assert protocol.arguments["volume_output"] == on
        *prescans, main = _chain(plugin.generate(SYSTEM, protocol))
        assert not any(_output_starts(seq) for seq in prescans)
        return main, _output_starts(main)

    _, off = outputs(0)
    main, on = outputs(1)

    assert plugin.listing()[UIParam.user_value(35)].value == 0
    assert off == []
    assert len(on) == volumes
    assert on[0] < main.definitions["TR"][0]
    assert np.diff(on) == pytest.approx(main.definitions["TR"][0])


def _output_starts(seq):
    """The start times of the blocks of ``seq`` that play a digital output."""
    starts, time = [], 0.0
    for n in range(1, seq.num_blocks + 1):
        events = getattr(seq.get_block(n), "trig", [])
        if any(event.type == "output" for event in events):
            starts.append(time)
        time += seq.block_durations[n]
    return starts


@pytest.mark.parametrize("name", ["epi2d", "epi3d", "fse3d", "fse_pd3d"])
def test_an_echo_train_states_the_echo_spacing_of_its_design(zoo, name):
    plugin = zoo[name]
    protocol = _protocol(plugin, CHANGED[name])

    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _chain(plugin.generate(SYSTEM, protocol))[-1]

    assert evaluation.echo_spacing == pytest.approx(main.definitions["EchoSpacing"][0])


@pytest.mark.parametrize("name", ["epi2d", "epi3d"])
def test_an_oversampled_epi_states_the_bandwidth_of_a_pixel_of_its_field_of_view(
    zoo, name
):
    plugin = zoo[name]
    protocol = _protocol(plugin, CHANGED[name] | {"num_frames": 3})

    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _chain(plugin.generate(SYSTEM, protocol))[-1]

    tables = main.libraries()
    samples, dwell = tables.adc[tables.blocks[tables.blocks[:, 4] > 0, 4][0] - 1, :2]
    n_x = main.definitions["Matrix"][0]
    assert samples >= 2 * n_x
    assert evaluation.pixel_bandwidth == pytest.approx(1.0 / (dwell * samples))
    # A frame of the time series is a volume.
    assert evaluation.frame_time == pytest.approx(evaluation.protocol[UIParam.TR])


def test_a_single_frame_and_a_gradient_echo_state_no_frame_time_and_no_echo_spacing(
    zoo,
):
    epi = zoo["epi2d"].evaluate(SYSTEM, _protocol(zoo["epi2d"], CHANGED["epi2d"]))
    gre = zoo["gre2d"].evaluate(SYSTEM, _protocol(zoo["gre2d"], CHANGED["gre2d"]))

    assert epi.frame_time is None
    assert (gre.echo_spacing, gre.pixel_bandwidth, gre.frame_time) == (None, None, None)


def test_an_ungated_cine_states_a_frame_of_every_line(zoo):
    plugin = zoo["bssfp2d"]
    protocol = _protocol(plugin, CHANGED["bssfp2d"] | {"num_frames": 4})

    evaluation = plugin.evaluate(SYSTEM, protocol)

    _, lines = cartesian_2d(app_arguments(plugin, protocol))
    assert evaluation.frame_time == pytest.approx(
        lines * evaluation.protocol[UIParam.TR]
    )


def test_a_cine_is_gated_at_the_heart_rate_asked_for(zoo):
    plugin = zoo["bssfp2d"]

    assert plugin.listing()[UIParam.HEART_RATE].value == 60
    assert _protocol(plugin, {"heart_rate": 80}).arguments["heart_rate_bpm"] == 80


@pytest.mark.parametrize(
    ("name", "gating"),
    [("bssfp2d", "prospective"), ("bssfp2d+RETROSPECTIVE", "retrospective")],
)
@pytest.mark.parametrize("ry", [2, 3])  # Ry 3 leaves a shorter last segment
def test_an_ecg_trigger_gates_the_cine_with_a_segment_per_nominal_heartbeat(
    zoo, name, gating, ry
):
    plugin = zoo[name]
    module = SimpleNamespace(**type(plugin).generate.__globals__)
    changes = {"trigger_type": "physio2", "Ry": ry, "num_frames": 20}
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    gated = module._gated(plugin, SYSTEM, protocol)
    main = _main(plugin, protocol)

    assert gated["gating"] == gating
    lines = main.definitions["TR"][0] * gated["views_per_segment"] * 20
    assert lines <= 1.0 - gated["trigger_delay"]
    phases = _phase_labels(main)
    assert (
        abs(evaluation.duration - main.duration()[0])
        <= 2 * SYSTEM.block_duration_raster
    )
    if gating == "prospective":
        # One trigger opens the slice, and the heartbeats after the first
        # start a nominal heartbeat apart: within a repetition of it.
        segments = len(
            module._segments(_arguments(plugin, protocol), gated["views_per_segment"])
        )
        assert phases == set(range(20))
        assert segments - 1 < evaluation.duration < segments * 1.0 + 0.1
        assert _triggers(main) == 1


@pytest.mark.parametrize("delay_ms", [0.0, 50.0])
def test_a_prospective_slice_is_one_train_from_its_trigger_on(zoo, delay_ms):
    plugin = zoo["bssfp2d"]
    changes = {"trigger_type": "physio2", "num_frames": 5, "trigger_delay": delay_ms}
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _main(plugin, protocol)
    first = main.get_block(1)

    assert _triggers(main) == 1
    assert first.trig is not None and first.rf is not None
    assert (
        abs(evaluation.duration - main.duration()[0])
        <= 2 * SYSTEM.block_duration_raster
    )


def _arguments(plugin, protocol):
    from pulserver._zoo._evaluation import arguments

    return arguments(plugin, protocol)


def _triggers(sequence):
    """The blocks of ``sequence`` that wait for a trigger."""
    return sum(
        getattr(sequence.get_block(b), "trig", None) is not None
        for b in range(1, sequence.num_blocks + 1)
    )


def _phase_labels(sequence):
    """The values ``PHS`` holds at the readouts of ``sequence``."""
    return set(np.asarray(sequence.evaluate_labels(evolution="adc")["PHS"]).tolist())


def test_a_respiratory_trigger_opens_every_segment_of_the_cine(zoo):
    plugin = zoo["bssfp2d"]
    module = SimpleNamespace(**type(plugin).generate.__globals__)
    protocol = _protocol(plugin, {"trigger_type": "physio1", "num_frames": 4})

    evaluation = plugin.evaluate(SYSTEM, protocol)
    gated = module._gated(plugin, SYSTEM, protocol)
    main = _main(plugin, protocol)
    segments = module._segments(
        _arguments(plugin, protocol), gated["views_per_segment"]
    )
    triggered = [
        main.get_block(b).trig
        for b in range(1, main.num_blocks + 1)
        if getattr(main.get_block(b), "trig", None)
    ]
    breath = 60.0 / module.RESPIRATORY_RATE_BPM

    assert gated["gating"] == "prospective"
    assert gated["trigger_window"] >= module.RESPIRATORY_WINDOW
    assert len(triggered) == len(segments)
    assert {trig[0].channel for trig in triggered} == {"physio1"}
    assert (len(segments) - 1) * breath < evaluation.duration < len(segments) * breath


def test_an_ecg_trigger_window_has_every_heartbeat_wait_for_its_trigger(zoo):
    plugin = zoo["bssfp2d"]
    module = SimpleNamespace(**type(plugin).generate.__globals__)
    changes = {"trigger_type": "physio2", "num_frames": 8, "trigger_window": 150.0}
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    gated = module._gated(plugin, SYSTEM, protocol)
    main = _main(plugin, protocol)
    segments = module._segments(
        _arguments(plugin, protocol), gated["views_per_segment"]
    )
    tr = main.definitions["TR"][0]

    assert _triggers(main) == len(segments)
    leading = module.PROSPECTIVE_DUMMIES * tr
    assert leading + 8 * gated["views_per_segment"] * tr <= 1.0 - 0.15
    assert _phase_labels(main) == set(range(8))
    assert (len(segments) - 1) * 1.0 < evaluation.duration < len(segments) * 1.0


def test_a_golden_free_running_cine_reads_every_line_each_frame(zoo):
    plugin = zoo["bssfp2d+GOLDEN"]
    protocol = _protocol(plugin, CHANGED["bssfp2d"] | {"num_frames": 3, "Ry": 2})

    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _main(plugin, protocol)
    labels = main.evaluate_labels(evolution="adc")
    lines = np.asarray(labels["LIN"])

    assert sorted(lines[: lines.size // 3].tolist()) == list(range(48))
    assert lines[:4].tolist() != [0, 1, 2, 3]
    assert main.definitions["Ordering"] == "golden"
    assert evaluation.frame_time == pytest.approx(48 * main.definitions["TR"][0])


def test_interleaved_real_time_frames_together_sample_the_central_lines_once(zoo):
    plugin = zoo["bssfp2d+INTERLEAVED"]
    changes = CHANGED["bssfp2d"] | {"num_frames": 6, "Ry": 3, "user12_value": 50.0}
    protocol = _protocol(plugin, changes)

    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _main(plugin, protocol)
    labels = main.evaluate_labels(evolution="adc")
    lines, phases = np.asarray(labels["LIN"]), np.asarray(labels["PHS"])

    first_three = np.sort(lines[phases < 3])
    assert first_three.tolist() == list(range(12, 36))
    assert set(lines[phases == 0]).isdisjoint(lines[phases == 1])
    assert evaluation.frame_time == pytest.approx(8 * main.definitions["TR"][0])
    chain = _chain(plugin.generate(SYSTEM, protocol))
    played = sum(part.duration()[0] for part in chain)
    assert abs(evaluation.duration - played) <= 2 * SYSTEM.block_duration_raster


@pytest.mark.parametrize(
    ("name", "changes", "stated"),
    [
        ("bssfp2d", {}, ("none", "sequential")),
        ("bssfp2d+GOLDEN", {}, ("none", "golden")),
        ("bssfp2d+INTERLEAVED", {}, ("none", "interleaved")),
        ("bssfp2d", {"trigger_type": "physio2"}, ("prospective", "sequential")),
        (
            "bssfp2d+RETROSPECTIVE",
            {"trigger_type": "physio2"},
            ("retrospective", "sequential"),
        ),
    ],
)
def test_the_cine_states_its_gating_and_view_order_to_the_reconstruction(
    zoo, name, changes, stated
):
    plugin = zoo[name]
    protocol = _protocol(plugin, CHANGED["bssfp2d"] | {"num_frames": 6} | changes)

    main = _main(plugin, protocol)
    listed = str(main.definitions["ReconParameters"]).split()

    assert {"Gating", "Ordering", "CardiacPhases"} <= set(listed)
    assert (main.definitions["Gating"], main.definitions["Ordering"]) == stated
    assert np.atleast_1d(main.definitions["CardiacPhases"])[0] == 6


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shipped_sequence_states_its_imaging_mode_and_refuses_the_other(
    name, zoo
):
    plugin = zoo[name]
    stated = plugin.protocol[UIParam.IMAGING_MODE]
    other = next(mode for mode in ImagingMode if mode != stated.value)

    assert isinstance(stated, StatedParam)
    assert stated.value == (
        ImagingMode.THREE_D if name.endswith("3d") else ImagingMode.TWO_D
    )
    assert "imaging_mode" not in _protocol(plugin).arguments
    with pytest.raises(ValueError, match=f"imaging_mode is {stated.value}"):
        _protocol(plugin, {UIParam.IMAGING_MODE: other})


TWO_D = [name for name in SHIPPED if name.endswith("2d")]
SLABS = [name for name in SHIPPED if name.endswith("3d") and name != "zte3d"]


@pytest.mark.parametrize("name", TWO_D)
def test_every_2d_sequence_takes_its_slice_thickness_and_spacing(name, zoo):
    protocol = zoo[name].protocol

    assert UIParam.SLICE_THICKNESS in protocol and UIParam.SLICE_SPACING in protocol


def test_a_slab_sequence_takes_the_thickness_of_a_location_in_place_of_the_slabs():
    def app(system, *, fov_z=0.128, n_z=64, other=1):
        return fov_z, n_z, other

    wrapped = slab(app)

    assert inspect.signature(wrapped).parameters["slice_thickness"].default == 0.002
    assert wrapped(None, n_z=12, slice_thickness=1.5e-3) == (
        pytest.approx(0.018),
        12,
        1,
    )


@pytest.mark.parametrize("name", SLABS)
def test_every_slab_sequence_is_prescribed_by_its_locations_and_their_thickness(
    name, zoo
):
    plugin = zoo[name]
    parameters = inspect.signature(plugin.app).parameters

    assert "slice_thickness" in parameters and "fov_z" not in parameters
    assert (
        UIParam.SLICE_THICKNESS in plugin.protocol
        and UIParam.NSLICES in plugin.protocol
    )


def test_a_3d_sequence_achieves_the_thickness_of_one_location_whatever_their_number(
    zoo,
):
    plugin = zoo["gre3d"]
    for locations in (16, 32):
        evaluation = plugin.evaluate(
            SYSTEM,
            _protocol(
                plugin,
                {"nslices": locations, "slice_thickness": 2.0, "nx": 64, "ny": 32},
            ),
        )
        assert evaluation.protocol[UIParam.SLICE_THICKNESS] == pytest.approx(2e-3)


@pytest.mark.parametrize("name", SHIPPED)
def test_every_shared_control_a_sequence_takes_is_named_at_its_own_user_cv(name, zoo):
    plugin = zoo[name]
    taken = inspect.signature(plugin.app).parameters
    bound = {
        getattr(entry, "argument", None)
        for key, entry in plugin.protocol.items()
        if not key.startswith("user")
    }

    for index, (arguments, label, factory) in [*enumerate(SHARED), *PLACED.items()]:
        free = [a for a in arguments if a in taken and a not in bound]
        listed = UIParam.user_value(index) in plugin.protocol
        assert listed == bool(free), arguments
        if listed:
            entry = plugin.protocol[UIParam.user_value(index)]
            assert entry.argument == free[0]
            # A sequence without an automatic value loses the label's mention of it.
            if getattr(factory(free[0]), "automatic", None) != getattr(
                entry, "automatic", None
            ):
                label = label.split(",")[0]
            if name.startswith("mprage"):
                label = LINE_SPACING.get(free[0], label)
            assert plugin.protocol[UIParam.user_name(index)].text == label


def test_a_dummy_scan_count_set_through_its_user_cv_reaches_the_design(zoo):
    plugin = zoo["gre2d"]
    request = {"nx": 32, "ny": 32}

    lengths = [
        len(
            plugin.app(
                SYSTEM, **_protocol(plugin, request | {"user0_value": n}).arguments
            ).block_events
        )
        for n in (0, 8)
    ]

    assert lengths[1] > lengths[0]


def test_a_dummy_scan_count_of_minus_one_plays_until_the_steady_state(zoo):
    plugin = zoo["gre2d"]
    protocol = _protocol(plugin, {"nx": 32, "ny": 32, "user0_value": -1})

    assert plugin.listing()[UIParam.user_value(0)].value == -1
    assert protocol.arguments["n_dummy"] is None
    assert protocol.to_wire()[UIParam.user_value(0)] == -1


def test_a_sequence_that_counts_its_own_dummies_offers_no_steady_state_choice(zoo):
    entry = zoo["mprage3d"].protocol.get(UIParam.user_value(0))

    assert entry is None or entry.automatic is None


def test_an_echo_spacing_of_zero_is_the_shortest_one(zoo):
    plugin = zoo["fse3d"]
    request = {"nx": 64, "ny": 32, "nslices": 16, "etl": 16}

    shortest = plugin.app(
        SYSTEM, **_protocol(plugin, request | {"user7_value": 0.0}).arguments
    )

    assert shortest.definitions["EchoSpacing"][0] > 0.0


@pytest.mark.parametrize("name", ["gre_multiecho2d", "gre_multiecho3d"])
def test_a_multi_echo_gradient_echo_spaces_its_echoes_by_the_shared_echo_spacing(
    name, zoo
):
    plugin = zoo[name]
    request = {"nx": 64, "ny": 32, "nslices": 8, "num_echoes": 3}

    def echo_times(spacing_ms):
        designed = plugin.app(
            SYSTEM, **_protocol(plugin, request | {"user7_value": spacing_ms}).arguments
        )
        main = designed if isinstance(designed, pp.Sequence) else designed[-1]
        return np.asarray(main.definitions["TE"])

    shortest, spaced = echo_times(0.0), echo_times(10.0)

    assert UIParam.TE2 not in plugin.protocol
    assert len(spaced) == 3
    assert np.diff(spaced) == pytest.approx(10e-3, abs=1e-5)
    assert np.diff(shortest).max() < 10e-3


def test_poisson_disc_views_are_counted_as_the_draw_holds_them(zoo):
    """The scan time of a Poisson-disc scan is that of the draw, not of the lattice at the same undersampling."""
    changes = {"num_echoes": 2, "nslices": 64, "ny": 96, "Ry": 2, "Rz": 4}
    lattice = zoo["gre_multiecho3d"]
    poisson = zoo["gre_multiecho3d+POISSON"]

    on_lattice = lattice.evaluate(SYSTEM, _protocol(lattice, changes)).duration
    drawn = poisson.evaluate(SYSTEM, _protocol(poisson, changes)).duration

    assert drawn != pytest.approx(on_lattice)


def test_the_sampling_option_sits_on_an_own_entry_the_console_reaches(zoo):
    """user45 maps to no console entry on a GE scanner: the option is listed at the plugin's first own entry, whatever the other options."""
    from pulserver._zoo._user import OWN

    for name in ("gre_multiecho3d", "gre_multiecho3d+POISSON", "gre_multiecho3d+WAVE"):
        protocol = zoo[name].protocol

        assert OWN < 45
        assert type(protocol[UIParam.user_value(OWN)]).__name__ == "OptionParam"
        assert protocol[UIParam.user_name(OWN)].text.startswith("View sampling")
        assert UIParam.user_value(45) not in protocol


def test_the_qsm_anatomy_option_sits_on_the_own_entry_after_the_sampling(zoo):
    """QSM anatomy is user13 (user12 is the view sampling), its choices phantom, brain and body in that order."""
    from pulserver._zoo._user import OWN
    from pulserver._zoo.sequences.gre_multiecho3d import QSM_ANATOMIES

    assert QSM_ANATOMIES == ("phantom", "brain", "body")
    for name in ("gre_multiecho3d", "gre_multiecho3d+POISSON", "gre_multiecho3d+WAVE"):
        protocol = zoo[name].protocol

        assert type(protocol[UIParam.user_value(OWN + 1)]).__name__ == "OptionParam"
        assert protocol[UIParam.user_name(OWN + 1)].text.startswith("QSM anatomy")


def test_the_main_sequence_states_the_qsm_anatomy_for_the_reconstruction():
    """The reconstruction reads the anatomy from the header: the sequence lists QsmAnatomy as a recon parameter, as the option's index."""
    import pypulseqpp as pp

    from pulserver._zoo.sequences import gre_multiecho3d as plugin
    from pulserver.design import RECON_PARAMETERS

    designed = plugin._stating_anatomy(lambda: [pp.Sequence(), pp.Sequence()])()

    assert designed[0].get_definition(RECON_PARAMETERS) in (None, "")
    assert designed[-1].get_definition(RECON_PARAMETERS) == "QsmAnatomy"
    assert designed[-1].get_definition("QsmAnatomy") == [
        plugin.QSM_ANATOMIES.index(plugin.QSM_ANATOMY)
    ]


@pytest.mark.skipif(
    importlib.util.find_spec("blochsim") is None, reason="blochsim is not installed"
)
def test_an_optimized_fse3d_train_is_designed_with_blochsim_on_the_cpu(monkeypatch):
    """A host card blochsim carries no kernels for must never be asked to design a train."""
    import contextlib

    from blochsim import _execution

    asked = []
    real = _execution.execution

    @contextlib.contextmanager
    def recording(target="auto", **kwargs):
        asked.append(target)
        with real(target, **kwargs):
            yield

    monkeypatch.setattr(_execution, "execution", recording)
    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": "optimized"})
    plugin.app(
        pp.Opts(),
        fov_x=0.2,
        fov_y=0.2,
        slice_thickness=2e-3,
        n_x=32,
        n_y=16,
        n_z=8,
        etl=8,
        tr=1.0,
    )
    assert asked and set(asked) == {"cpu"}


@WITH_BLOCHSIM
@pytest.mark.parametrize("mode", ["busse", "busse_dual_region"])
def test_busse_evaluation_counts_startup_and_matches_generated_scan_time(mode):
    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": mode})
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 20,
        "TR": 1800000,
        "user0_value": 0,
    }
    if mode == "busse_dual_region":
        request |= {"user12_value": 900.0, "user13_value": 28}
    protocol = _protocol(plugin, request)
    evaluation = plugin.evaluate(SYSTEM, protocol)
    chain = _chain(plugin.generate(SYSTEM, protocol))
    main = chain[-1]
    rounding = SYSTEM.block_duration_raster * sum(map(_excitations, chain))
    assert evaluation.duration == pytest.approx(
        sum(s.duration()[0] for s in chain), abs=rounding + 1e-9
    )
    assert int(main.definitions["StartupEchoes"][0]) == 6
    assert main.definitions["RefocusingFlipAngles"][0] == pytest.approx(120.0)
    assert main.check_timing()[0]
    for index, argument in (
        (14, "busse_minimum_angle_deg"),
        (15, "busse_centre_angle_deg"),
        (16, "busse_startup_echoes"),
        (17, "busse_centre_echo"),
        (19, "crusher_cycles"),
    ):
        assert plugin.protocol[UIParam.user_value(index)].argument == argument
    # User 18 was the RF dead-time overlap, which every train now plays.
    assert UIParam.user_value(18) not in plugin.protocol
    assert plugin.protocol[UIParam.FLIP].argument == "busse_maximum_angle_deg"


@WITH_BLOCHSIM
def test_a_shuffled_fse3d_plays_the_busse_train_unless_another_train_is_chosen():
    shuffled = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"ordering": "shuffling"})
    assert shuffled.options["refocusing"] == "busse"
    assert shuffled.protocol[UIParam.FLIP].argument == "busse_maximum_angle_deg"
    constant = load_plugin(
        _plugins.SEQUENCES / "fse3d.py",
        {"ordering": "shuffling", "refocusing": "constant"},
    )
    assert constant.options["refocusing"] == "constant"
    assert (
        load_plugin(_plugins.SEQUENCES / "fse3d.py").options["refocusing"] == "constant"
    )


@WITH_BLOCHSIM
def test_a_request_stating_constant_refocusing_for_a_shuffled_fse3d_keeps_it():
    from pulserver.host import _service as service

    plugins = (_plugins.SEQUENCES,)
    options = {
        entry.name: (key, entry) for key, entry in shipped_options("fse3d").items()
    }

    def block(**chosen):
        return value_block(
            {options[n][0]: options[n][1].choices.index(c) for n, c in chosen.items()}
        )

    stated = service._variant(
        plugins, "fse3d", block(ordering="shuffling", refocusing="constant")
    )
    assert dict(stated.options) == {"ordering": "shuffling", "refocusing": "constant"}
    unstated = service._variant(plugins, "fse3d", block(ordering="shuffling"))
    assert dict(unstated.options) == {"ordering": "shuffling"}


@WITH_BLOCHSIM
def test_busse_effective_te_selects_an_echo_and_explicit_echo_takes_precedence():
    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": "busse"})
    common = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 20,
        "TR": 1800000,
        "user0_value": 0,
    }
    default = plugin.evaluate(SYSTEM, _protocol(plugin, common))
    requested_te = default.protocol.arguments["busse_effective_te"] * 1e6 + 5000.0
    later = plugin.evaluate(SYSTEM, _protocol(plugin, common | {"TE": requested_te}))
    assert (
        later.protocol.arguments["busse_effective_te"]
        > default.protocol.arguments["busse_effective_te"]
    )
    explicit = plugin.evaluate(
        SYSTEM, _protocol(plugin, common | {"TE": requested_te, "user17_value": 5})
    )
    assert (
        explicit.protocol.arguments["busse_effective_te"]
        < later.protocol.arguments["busse_effective_te"]
    )


@pytest.mark.parametrize(
    ("name", "options", "changes", "refused"),
    [
        (
            "fse3d",
            {"refocusing": "busse"},
            {
                "user14_value": 40.0,
                "user15_value": 50.0,
                "flip": 179.0,
                "user16_value": 0,
            },
            "do not give a feasible refocusing train",
        ),
        ("fse3d", {"refocusing": "busse"}, {"user15_value": 20.0}, "minimum < centre"),
        (
            "fse_pd3d",
            {},
            {
                "flip": 120.0,
                "user14_value": 90.0,
                "user15_value": 80.0,
                "user22_value": 0.3,
            },
            "do not give a feasible signal envelope",
        ),
    ],
)
def test_a_prescription_no_train_realizes_is_refused_by_the_evaluation_as_by_the_design(
    name, options, changes, refused
):
    """The evaluation bounds the train at its largest angle, and still asks the solve whether a train exists."""
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py", options)
    request = {"nx": 64, "ny": 32, "nslices": 8, "etl": 20, "TR": 1800000} | changes

    reply = plugin.validate(SYSTEM, request)

    assert not reply.valid
    assert refused in reply.info
    with pytest.raises(ValueError, match=refused):
        plugin.generate(SYSTEM, _protocol(plugin, request))


@WITH_BLOCHSIM
@pytest.mark.parametrize(
    ("name", "options", "changes", "refused"),
    [
        ("fse3d", {}, {"TE": 44000}, "TE must be Minimum"),
        ("fse3d", {"refocusing": "busse"}, {"user17_value": -1}, "must be 0"),
        ("fse_pd3d", {}, {"TE": 44000, "user17_value": -1}, "must be 0"),
    ],
)
def test_a_centre_echo_the_busse_radial_order_cannot_play_is_refused_by_the_evaluation_as_by_the_design(
    name, options, changes, refused
):
    """The busse radial order acquires the centre of k-space at the first echo, whatever the console carries over."""
    plugin = load_plugin(
        _plugins.SEQUENCES / f"{name}.py", options | {"ordering": "busse_radial"}
    )
    request = {"nx": 64, "ny": 32, "nslices": 8, "etl": 20, "TR": 1800000}

    assert plugin.validate(SYSTEM, request | {"TE": TEPreset.MINIMUM}).valid
    reply = plugin.validate(SYSTEM, request | changes)

    assert not reply.valid
    assert refused in reply.info
    with pytest.raises(ValueError, match="busse_radial requires centre echo 0"):
        plugin.generate(SYSTEM, _protocol(plugin, request | changes))


@pytest.mark.parametrize(
    ("name", "options"), [("fse3d", {"refocusing": "busse"}), ("fse_pd3d", {})]
)
def test_the_shortest_te_of_a_prescribed_signal_train_is_replied_as_a_time(
    name, options
):
    """A console that asks for the Minimum preset shows the TE the reply resolves it to."""
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py", options)
    request = {"nx": 64, "ny": 32, "nslices": 8, "etl": 20, "TR": 1800000}

    reply = plugin.validate(SYSTEM, request | {"TE": TEPreset.MINIMUM})

    assert reply.valid, reply.info
    assert reply.values["TE"] > 0
    main = _main(plugin, _protocol(plugin, reply.values))
    assert reply.values["TE"] == pytest.approx(
        1e6 * main.definitions["EffectiveEchoTime"][0], abs=101
    )


@WITH_BLOCHSIM
@pytest.mark.parametrize("mode", ["busse", "busse_dual_region"])
def test_a_busse_layout_plays_at_least_the_rf_power_of_every_train_of_the_design(mode):
    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": mode})
    request = {"nx": 64, "ny": 32, "nslices": 8, "etl": 20, "TR": 1800000}
    if mode == "busse_dual_region":
        request |= {"user12_value": 900.0, "user13_value": 28}
    protocol = _protocol(plugin, request)
    evaluation = plugin.evaluate(SYSTEM, protocol)
    main = _main(plugin, protocol)
    instances = main.rf_instances()
    pulses = np.flatnonzero(main.libraries().blocks[:, 0])
    starts = [
        int(block)
        for block, definition in zip(pulses, instances.definition, strict=True)
        if instances.definitions[definition].use == "excitation"
    ]
    ends = np.cumsum(main.libraries().block_durations)
    bound = _layout_power(evaluation.rf_layout)
    for first, last in zip(starts, [*starts[1:], ends.size], strict=True):
        duration = ends[last - 1] - (ends[first - 1] if first else 0.0)
        assert bound >= main.calc_rf_power(block_range=(first + 1, last))[3] / duration


def test_the_te_and_rms_angle_of_a_train_are_solved_for_once_under_a_warm_server():
    from pulserver._zoo._fse import SolvedTrain, solved_train
    from pulserver.host import _memo

    solved = []

    def train(system, etl=8):
        solved.append(etl)
        if etl > 100:
            raise ValueError("no train this long")
        return SimpleNamespace(
            definitions={
                "EffectiveEchoTime": [1e-3 * etl],
                "RefocusingFlipAngles": [3.0 * etl, 4.0 * etl],
            }
        )

    def found(etl):
        rms = np.sqrt(12.5) * etl
        return SolvedTrain(1e-3 * etl, rms, rms)

    # A call answered in its own process keeps nothing.
    assert solved_train(train, SYSTEM, {"etl": 8}) == pytest.approx(found(8))
    assert solved_train(train, SYSTEM, {"etl": 8}) == pytest.approx(found(8))
    assert solved == [8, 8]
    _memo.start()
    try:
        del solved[:]
        assert solved_train(train, SYSTEM, {"etl": 8}) == pytest.approx(found(8))
        assert solved_train(train, SYSTEM, {"etl": 8}) == pytest.approx(found(8))
        assert solved_train(train, SYSTEM, {"etl": 16}) == pytest.approx(found(16))
        for _ in range(2):
            with pytest.raises(ValueError, match="no train this long"):
                solved_train(train, SYSTEM, {"etl": 200})
        assert solved == [8, 16, 200]
        # Other limits are another train.
        slower = design_system({**LIMITS, "max_slew": 100.0})
        assert solved_train(train, slower, {"etl": 8}) == pytest.approx(found(8))
        assert solved == [8, 16, 200, 8]
    finally:
        _memo.stop()


@WITH_BLOCHSIM
@pytest.mark.parametrize(
    ("name", "options", "changes"),
    [
        ("fse3d", {"refocusing": "busse_dual_region"}, {"user13_value": 28}),
        ("fse_pd3d", {"dual_region": True}, {"etl": 28, "user23_value": 120}),
        ("fse_pd3d", {"dual_region": True, "pd_target": True}, {"etl": 28}),
    ],
)
def test_the_periphery_train_an_evaluation_solves_is_the_one_its_design_plays(
    name, options, changes
):
    """The evaluation solves one centre train; the periphery's angles follow from the endpoint controls it states."""
    from pulserver._zoo._fse import _periphery_angles

    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py", options)
    request = {"nx": 64, "ny": 32, "nslices": 8, "etl": 20, "TR": 1800000}
    request |= {"user12_value": 900.0, "user13_value": 20} | changes
    protocol = _protocol(plugin, request)
    unfitted = protocol.arguments | {"busse_optimize": False, "pd_optimize": False}
    scan = plugin.app(SYSTEM, **unfitted)
    one = {"ry": protocol.arguments["n_y"], "rz": protocol.arguments["n_z"]}
    one |= {"n_acs_y": 0, "n_acs_z": 0, "n_dummy": 0}
    centre = plugin.app(SYSTEM, **(unfitted | one))

    found = _periphery_angles(plugin.app, centre.definitions, unfitted)

    assert scan.definitions["NumShots"][0] > 1
    assert found == pytest.approx(
        scan.definitions["RefocusingFlipAnglesPeriphery"], abs=1e-6
    )


@WITH_BLOCHSIM
@pytest.mark.parametrize("mode", ["busse", "busse_dual_region"])
def test_busse_listing_and_evaluation_import_no_torch(tmp_path, mode):
    (tmp_path / "torch.py").write_text("raise SystemExit('torch imported')\n")
    probe = f"LIMITS = {LIMITS!r}\n{LIST_AND_EVALUATE}"
    found = subprocess.run(
        [sys.executable, "-S", "-c", probe, mode],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])},
        check=False,
    )
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "busse"


@WITH_BLOCHSIM
@pytest.mark.parametrize(
    "mode", ["constant", "dual_region", "busse", "busse_dual_region"]
)
def test_fse_ordering_choices_keep_their_indices_across_refocusing_modes(mode):
    from pulserver.design import OptionParam

    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": mode})
    ordering = next(
        entry
        for entry in plugin.protocol.values()
        if isinstance(entry, OptionParam) and entry.name == "ordering"
    )
    assert ordering.choices == (
        "radial",
        "shuffling",
        "busse_radial",
        "pclo",
        "buonincontri_golden",
    )


@WITH_BLOCHSIM
def test_busse_ui_te_and_mrd_annotation_use_contrast_equivalent_te():
    from pulserver.mrd import SequenceDefinitions

    plugin = load_plugin(_plugins.SEQUENCES / "fse3d.py", {"refocusing": "busse"})
    assert plugin.protocol[UIParam.TE].argument == "busse_effective_te"
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 40,
        "TR": 1800000,
        "TE": 54000,
        "user0_value": 0,
    }
    evaluation = plugin.evaluate(SYSTEM, _protocol(plugin, request))
    main = _chain(plugin.generate(SYSTEM, evaluation.protocol))[-1]
    effective = float(main.definitions["EffectiveEchoTime"][0])
    physical = float(main.definitions["TE"][0])
    assert physical > effective
    assert effective == pytest.approx(
        evaluation.protocol.arguments["busse_effective_te"], abs=1.01e-4
    )
    assert SequenceDefinitions.from_sequence(main).te == (effective,)


def test_pd_ui_te_and_mrd_annotation_use_contrast_equivalent_te():
    from pulserver.mrd import SequenceDefinitions

    plugin = load_plugin(_plugins.SEQUENCES / "fse_pd3d.py")
    assert plugin.protocol[UIParam.TE].argument == "pd_effective_te"
    assert plugin.protocol[UIParam.FLIP].argument == "pd_maximum_angle_deg"
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 20,
        "TR": 1800000,
        "TE": 28000,
        "user0_value": 0,
    }
    evaluation = plugin.evaluate(SYSTEM, _protocol(plugin, request))
    main = _chain(plugin.generate(SYSTEM, evaluation.protocol))[-1]
    effective = float(main.definitions["EffectiveEchoTime"][0])
    assert float(main.definitions["TE"][0]) > effective
    assert effective == pytest.approx(
        evaluation.protocol.arguments["pd_effective_te"], abs=1e-9
    )
    assert SequenceDefinitions.from_sequence(main).te == (effective,)


@pytest.mark.parametrize("options", [{}, {"dual_region": True}, {"fit_controls": True}])
def test_pd_listing_and_evaluation_import_no_torch(tmp_path, options):
    (tmp_path / "torch.py").write_text("raise SystemExit('torch imported')\n")
    probe = f"""LIMITS = {LIMITS!r}
from pulserver import _plugins
from pulserver.design import load_plugin
from pulserver.host._limits import design_system
plugin = load_plugin(_plugins.SEQUENCES / "fse_pd3d.py", {options!r})
plugin.listing()
assert plugin.validate(design_system(dict(LIMITS)), {{}}).valid
print("pd")
"""
    found = subprocess.run(
        [sys.executable, "-S", "-c", probe],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])},
        check=False,
    )
    assert found.returncode == 0, found.stderr
    assert found.stdout.strip() == "pd"


def test_pd_dual_region_duration_and_conservative_rf_cover_played_trains():
    plugin = load_plugin(_plugins.SEQUENCES / "fse_pd3d.py", {"dual_region": True})
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 28,
        "TR": 800000,
        "user0_value": 0,
        "user12_value": 400,
        "user13_value": 20,
        "user23_value": 140,
    }
    evaluation = plugin.evaluate(SYSTEM, _protocol(plugin, request))
    main = _chain(plugin.generate(SYSTEM, evaluation.protocol))[-1]
    assert main.check_timing()[0]
    assert evaluation.duration == pytest.approx(
        main.duration()[0], abs=SYSTEM.block_duration_raster * _excitations(main) + 1e-9
    )
    instances = main.rf_instances()
    pulses = np.flatnonzero(main.libraries().blocks[:, 0])
    starts = [
        int(block)
        for block, definition in zip(pulses, instances.definition, strict=True)
        if instances.definitions[definition].use == "excitation"
    ]
    ends = np.cumsum(main.libraries().block_durations)
    for first, last in zip(starts, [*starts[1:], ends.size], strict=True):
        duration = ends[last - 1] - (ends[first - 1] if first else 0.0)
        power = main.calc_rf_power(block_range=(first + 1, last))[3] / duration
        assert _layout_power(evaluation.rf_layout) >= power


@WITH_BLOCHSIM
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("fse3d", {"refocusing": "dual_region"}),
        ("fse3d", {"refocusing": "busse_dual_region"}),
        ("fse_pd3d", {"dual_region": True}),
    ],
)
def test_a_peripheral_tr_shorter_than_the_longest_train_is_refused_by_evaluation(
    name, options
):
    """The evaluation refuses what the generation would, with its message."""
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py", options)
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 28,
        "TR": 800000,
        "user0_value": 0,
        "user12_value": 20,
        "user13_value": 20,
    }
    protocol = _protocol(plugin, request)
    with pytest.raises(ValueError, match=r"TR of 20\.0 ms is shorter than") as refused:
        plugin.evaluate(SYSTEM, protocol)
    with pytest.raises(ValueError) as generated:
        plugin.generate(SYSTEM, protocol)
    assert str(refused.value) == str(generated.value)


def test_a_bandwidth_the_slew_rate_cannot_reach_is_stated_with_why():
    from pulserver._zoo._evaluation import bandwidth_note

    system = pp.Opts(adc_raster_time=2e-6)

    note = bandwidth_note(system, 500e3, 256, 4e-6)

    assert note.startswith(
        "bandwidth 250 kHz, not 500 kHz: under the design's gradient"
    )
    assert "0.512 ms its 256 samples take at 500 kHz" in note
    assert "2 us ADC raster" in note


def test_a_bandwidth_off_the_adc_raster_is_stated_as_rounded_to_it():
    from pulserver._zoo._evaluation import bandwidth_note

    system = pp.Opts(adc_raster_time=2e-6)

    note = bandwidth_note(system, 400e3, 256, 2e-6)

    assert note == (
        "bandwidth 500 kHz, not 400 kHz: the sampling interval is a multiple of "
        "the 2 us ADC raster"
    )


def test_a_bandwidth_met_states_nothing():
    from pulserver._zoo._evaluation import bandwidth_note

    assert bandwidth_note(pp.Opts(adc_raster_time=2e-6), 250e3, 256, 4e-6) == ""


@WITH_BLOCHSIM
def test_golden_ordering_designs_a_dual_region_fse_with_that_ordering():
    plugin = load_plugin(
        _plugins.SEQUENCES / "fse3d.py",
        {"refocusing": "dual_region", "ordering": "buonincontri_golden"},
    )
    protocol = _protocol(
        plugin,
        {
            "nslices": 16,
            "etl": 10,
            "nx": 64,
            "ny": 32,
            "TR": 1000000,
            "user12_value": 300.0,
            "user13_value": 20,
        },
    )
    designed = plugin.app(SYSTEM, **protocol.arguments)
    seq = designed[-1] if isinstance(designed, list) else designed
    assert seq.definitions["ResolvedViewOrdering"] == "buonincontri_golden"


@WITH_BLOCHSIM
@pytest.mark.parametrize("dual_region", [False, True])
def test_a_pd_target_train_stays_within_its_flip_and_lasts_its_evaluation(
    dual_region,
):
    plugin = load_plugin(
        _plugins.SEQUENCES / "fse_pd3d.py",
        {"pd_target": True, "dual_region": dual_region},
    )
    assert plugin.protocol[UIParam.FLIP].argument == "pd_target_maximum_angle_deg"
    request = {
        "nx": 64,
        "ny": 32,
        "nslices": 8,
        "etl": 28,
        "TR": 800000,
        "flip": 140.0,
        "user0_value": 0,
    }
    if dual_region:
        request |= {"user12_value": 400, "user13_value": 20, "user32_value": 0.6}
    evaluation = plugin.evaluate(SYSTEM, _protocol(plugin, request))
    main = _chain(plugin.generate(SYSTEM, evaluation.protocol))[-1]
    assert main.check_timing()[0]
    assert main.definitions["FlipModulation"] == "pd_target"
    assert evaluation.duration == pytest.approx(
        main.duration()[0], abs=SYSTEM.block_duration_raster * _excitations(main) + 1e-9
    )
    angles = np.asarray(main.definitions["RefocusingFlipAngles"], dtype=float)
    if dual_region:
        periphery = main.definitions["RefocusingFlipAnglesPeriphery"]
        angles = np.append(angles, np.asarray(periphery, dtype=float))
    assert angles.max() <= 140.0 + 1e-6


def test_pd_target_option_offers_no_control_fitting():
    plugin = load_plugin(
        _plugins.SEQUENCES / "fse_pd3d.py", {"pd_target": True, "fit_controls": True}
    )
    assert plugin.app.keywords["pd_optimize"] is False


@pytest.mark.parametrize("field", [1.5, 3.0])
def test_an_inflow_mra_inverts_to_null_venous_blood_at_the_scanners_field(zoo, field):
    from pulserver._zoo.sequences.inflow_mra3d import BLOOD_T1_S

    plugin = zoo["inflow_mra3d"]
    system = copy.copy(SYSTEM)
    system.B0 = field
    nulled = _chain(plugin.generate(system, _protocol(plugin)))[-1]
    chosen = _chain(
        plugin.generate(
            system, _protocol(plugin, {"user15_value": 0, "prep_time": 900_000})
        )
    )[-1]

    assert nulled.definitions["InversionTime"][0] == pytest.approx(
        np.log(2.0) * BLOOD_T1_S[field]
    )
    assert chosen.definitions["InversionTime"][0] == pytest.approx(0.9)


def _shots(*flips):
    system = pp.Opts()
    seq = pp.Sequence(system)
    for flip in flips:
        seq.add_block(
            pp.make_block_pulse(np.deg2rad(flip), duration=1e-3, system=system)
        )
        seq.add_block(pp.make_delay(5e-3))
    return seq


def test_the_rf_of_shots_tiles_one_shot_as_often_as_it_plays():
    layout = rf_of_shots(_shots(30, 30), 2, 5, 1.0)

    assert len(layout.instances.definition) == 5
    assert len(set(layout.instances.amplitude)) == 1
    assert layout.period == 1.0


def test_the_rf_of_shots_refuses_shots_that_are_not_alike():
    with pytest.raises(ValueError, match="alike"):
        rf_of_shots(_shots(30, 60), 2, 5, 1.0)
    with pytest.raises(ValueError, match="alike"):
        rf_of_shots(_shots(30, 30, 30), 2, 5, 1.0)


#: EPI protocols that play a field pair, by name.
PAIRED = [
    pytest.param("epi2d", {"nx": 32, "ny": 32, "nslices": 4}, id="epi2d"),
    pytest.param("epi3d", {"nx": 32, "ny": 32, "nslices": 8}, id="epi3d"),
]


@pytest.mark.parametrize(("name", "changes"), PAIRED)
def test_the_field_pair_period_names_the_pair_files_of_the_chain(zoo, name, changes):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)

    (period,) = plugin.evaluate(SYSTEM, protocol).periods
    chain = _chain(plugin.generate(SYSTEM, protocol))

    stem = chain[-1].definitions["Name"]
    named = [chain[i].definitions["Name"] for i in period.subsequences]
    assert period.name == "field_pair"
    assert named == [f"{stem}_{name}" for name in FIELD_PAIR]


@pytest.mark.parametrize(("name", "changes"), PAIRED)
def test_a_field_pair_period_asked_back_lengthens_the_pair_and_the_scan_and_not_the_tr(
    zoo, name, changes
):
    plugin = zoo[name]
    protocol = _protocol(plugin, changes)
    plain = plugin.evaluate(SYSTEM, protocol)
    (period,) = plain.periods
    longer = 3 * period.period
    stretched = design_system(LIMITS | {"design_period_field_pair_us": 1e6 * longer})

    asked = plugin.evaluate(stretched, protocol)
    chain = _chain(plugin.generate(stretched, protocol))

    assert asked.periods == plain.periods
    assert asked.protocol.to_wire()["TR"] == plain.protocol.to_wire()["TR"]
    assert asked.rf_layout.period == pytest.approx(plain.rf_layout.period, rel=1e-12)
    assert asked.duration > plain.duration
    played = sum(seq.duration()[0] for seq in chain)
    rounding = SYSTEM.block_duration_raster * sum(map(_excitations, chain))
    assert abs(asked.duration - played) <= rounding + 1e-9
