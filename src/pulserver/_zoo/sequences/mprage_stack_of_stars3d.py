"""pypulseqpp's 3D MPRAGE on a stack of stars bound to the scanner UI, its partitions counted by the number of slices."""

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.mprage_stack_of_stars3D_sequence import (
    mprage_stack_of_stars3d,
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
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved,
    axis_views,
    nyquist_spokes,
    rf_layout,
)

#: Every partition plays the same in-plane readouts, so that the
#: reconstruction can Fourier transform along the partitions first.
PARTITION_ANGLE_SHIFT = "none"


class MprageStackOfStars3D(SequencePlugin):
    app = mprage_stack_of_stars3d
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
        UIParam.NSLICES: IntParam("n_z", range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness",
            default=1.0,
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.RZ: IntParam("rz", range_min=1, range_max=4),
        UIParam.user_name(0): Description("Dummy scans"),
        UIParam.user_value(0): IntParam("n_dummy", range_max=4096),
        UIParam.user_name(3): Description("Partial Fourier z"),
        UIParam.user_value(3): FloatParam(
            "partial_fourier_z", range_min=0.75, range_max=1.0, range_incr=0.01
        ),
        UIParam.user_name(5): Description("ACS lines z"),
        UIParam.user_value(5): IntParam("n_acs_z", range_min=0, range_max=128),
        UIParam.user_name(6): Description("Readout oversampling"),
        UIParam.user_value(6): FloatParam(
            "readout_oversampling", range_min=1.0, range_max=4.0, range_incr=0.1
        ),
        UIParam.user_name(7): Description("Line spacing (inner TR), 0 the shortest"),
        UIParam.user_value(7): FloatParam(
            "esp", default=0.0, unit="ms", scale=0.001, range_max=100.0, range_incr=0.01
        ),
    }

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, the wait that puts the
        # first excitation at the inversion time, the spokes of one partition
        # and the recovery to the TR. A shot of one spoke is designed at the
        # shortest TR, and the shot's duration follows from the spacing of its
        # excitations, its ``EchoSpacing``. The layout plays the inversion and
        # then the excitation once per spoke of a shot.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        if args["esp"] == 0:
            args["esp"] = None
        nyquist = nyquist_spokes(args["n"])
        excitations = len(range(0, nyquist, args["ry"]))
        partitions = axis_views(
            args["n_z"], args["rz"], args["n_acs_z"], args["partial_fourier_z"]
        )
        one = {
            "n_dummy": 0,
            "ry": nyquist,
            "rz": args["n_z"],
            "n_acs_z": 0,
            "partial_fourier_z": 1.0,
            "tr": None,
        }
        main = mprage_stack_of_stars3d(system, **(args | one))
        raster = system.block_duration_raster
        # The shot lasts until its last excitation has been played out, and
        # then the recovery of at least one raster.
        body = main.definitions["TR"][0] - raster
        body += (excitations - 1) * main.definitions["EchoSpacing"][0]
        tr = body + raster if args["tr"] is None else args["tr"]
        if tr - body < raster - 1e-9:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{(body + raster) * 1e3:.3f} ms one shot takes"
            )
        repetition = body + pp.round_to_raster(tr - body, raster)
        layout = rf_layout(main, scaled=True, period=repetition)
        instances = layout.instances
        # The inversion, then the excitation once per spoke.
        played = np.r_[0, np.tile(np.arange(1, len(instances.definition)), excitations)]
        return Evaluation(
            protocol.replace(achieved(self, main) | {UIParam.TR: repetition}),
            (args["n_dummy"] + partitions) * repetition,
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

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        if args["esp"] == 0:
            args["esp"] = None
        return mprage_stack_of_stars3d(system, **args)
