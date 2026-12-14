"""pypulseqpp's 3D MPRAGE on a stack of spirals bound to the scanner UI, its partitions counted by the number of slices."""

import functools

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.mprage_stack_of_spirals3D_sequence import (
    mprage_stack_of_spirals3d,
)

from pulserver.design import (
    ChoiceParam,
    Description,
    Evaluation,
    FloatParam,
    IntParam,
    RfLayout,
    SequencePlugin,
    StatedParam,
    TimeParam,
    option,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    LINE_SPACING,
    OPTIONS,
    OWN,
    achieved,
    arguments,
    axis_views,
    rf_layout,
    shortest_at_zero,
    slab,
    user_entries,
)

#: Variable-density spirals: adds how much sparser the periphery is sampled
#: than the centre as a user entry.
VARIABLE_DENSITY = option("variable_density", False, **OPTIONS["variable_density"])


class MprageStackOfSpirals3D(SequencePlugin):
    # Every partition plays the same in-plane readouts, so that the
    # reconstruction can Fourier transform along the partitions first.
    app = shortest_at_zero(
        slab(
            functools.partial(
                mprage_stack_of_spirals3d,
                partition_angle_shift="none",
                density="variable" if VARIABLE_DENSITY else "constant",
            )
        ),
        "esp",
    )
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.THREE_D),
        UIParam.EXCITATION: ChoiceParam(
            "excitation", Excitation, default=Excitation.SLAB
        ),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80000, presets={TEPreset.MINIMUM: None}
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=100_000,
            range_max=20_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.PREP_TIME: TimeParam("ti", range_min=50_000, range_max=5_000_000),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=1e3, range_max=1e6
        ),
        UIParam.FOV: FloatParam(
            "fov", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n", range_min=32, range_max=512, range_incr=2),
        UIParam.NUM_SHOTS: IntParam("n_shots", range_min=1, range_max=128),
        UIParam.NSLICES: IntParam("n_z", range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness",
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.RZ: IntParam("rz", range_min=1, range_max=4),
    }
    if VARIABLE_DENSITY:
        protocol |= {
            UIParam.user_name(OWN): Description("Periphery undersampling"),
            UIParam.user_value(OWN): FloatParam(
                "periphery_undersampling", range_min=1.0, range_max=8.0, range_incr=0.1
            ),
        }

    protocol |= user_entries(app, protocol, LINE_SPACING)

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, the wait that puts the
        # first excitation at the inversion time, the interleaves of one partition
        # and the recovery to the TR. A shot of one interleaf is designed at the
        # shortest TR, and the shot's duration follows from the spacing of its
        # excitations, its ``EchoSpacing``. The layout plays the inversion and
        # then the excitation once per interleaf of a shot.
        a = arguments(self, protocol)
        excitations = len(range(0, a["n_shots"], a["ry"]))
        partitions = axis_views(a["n_z"], a["rz"], a["n_acs_z"], a["partial_fourier_z"])
        one = {
            "n_dummy": 0,
            "ry": a["n_shots"],
            "rz": a["n_z"],
            "n_acs_z": 0,
            "partial_fourier_z": 1.0,
            "tr": None,
        }
        main = self.app(system, **(protocol.arguments | one))
        raster = system.block_duration_raster
        # The shot lasts until its last excitation has been played out, and
        # then the recovery of at least one raster.
        body = main.definitions["TR"][0] - raster
        body += (excitations - 1) * main.definitions["EchoSpacing"][0]
        tr = body + raster if a["tr"] is None else a["tr"]
        if tr - body < raster - 1e-9:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{(body + raster) * 1e3:.3f} ms one shot takes"
            )
        repetition = body + pp.round_to_raster(tr - body, raster)
        layout = rf_layout(main, scaled=True, period=repetition)
        instances = layout.instances
        # The inversion, then the excitation once per interleaf.
        played = np.r_[0, np.tile(np.arange(1, len(instances.definition)), excitations)]
        return Evaluation(
            protocol.replace(achieved(self, main) | {UIParam.TR: repetition}),
            (a["n_dummy"] + partitions) * repetition,
            rf_layout=RfLayout(
                pp.RfInstances(
                    instances.definitions,
                    instances.definition[played],
                    instances.amplitude[played],
                ),
                tuple(layout.control[i] for i in played),
                repetition,
            ),
            sequence=main,
        )
