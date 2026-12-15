"""pypulseqpp's stack-of-stars gradient echo bound to the scanner UI, its partitions counted by the number of slices.

One TR, in play order: the slab-selective excitation; the spoke with its
partition encode; the partition rewinder and spoiler.
"""

import math

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_stack_of_stars3D_sequence import (
    gre_stack_of_stars3d,
)

from pulserver.design import (
    AveragesParam,
    ChoiceParam,
    Description,
    Evaluation,
    FloatParam,
    GradLayout,
    GradRepetition,
    IntParam,
    RfLayout,
    SequencePlugin,
    StatedParam,
    TimeParam,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved_values,
    dummy_count,
    edge_arguments,
    pixel_bandwidth,
)

#: The directions a readout turned about the slice axis is designed in: the
#: physical axis an oblique prescription puts most of a readout on reads, of
#: the nearest of them, the cosine of half their spacing, within 2 %.
_DIRECTIONS = 8


class GreStackOfStars3D(SequencePlugin):
    app = gre_stack_of_stars3d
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
            "tr", range_min=2000, range_max=5_000_000, presets={TRPreset.MINIMUM: None}
        ),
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
            default=2.0,
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.RZ: IntParam("rz", range_min=1, range_max=4),
        UIParam.user_name(0): Description("Dummy scans, -1 until steady state"),
        UIParam.user_value(0): IntParam(
            "n_dummy", range_min=-1, range_max=4096, automatic=-1
        ),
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
        UIParam.NEX: AveragesParam(),
    }

    def evaluate(self, system, protocol):
        # A TR plays one spoke. Spokes in a few directions at the centre and edge
        # partitions are designed: the TR, the values it achieves and the largest
        # encodes the scan plays. The scan time counts the spokes of every acquired
        # partition.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        nyquist = math.ceil(math.pi / 2 * args["n"])
        spokes = len(range(0, nyquist, args["ry"]))
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_z"],
            args["rz"],
            args["n_acs_z"],
            partial_fourier=args["partial_fourier_z"],
        )
        partitions = len(calibrating) + len(imaging)
        one = (
            {"n_dummy": 0}
            | edge_arguments(args, "z")
            | {"ry": max(1, nyquist // _DIRECTIONS)}
        )
        main = gre_stack_of_stars3d(system, **(args | one))
        total = main.duration()[0]
        tr = total / max(1, round(total / main.definitions["TR"][0]))
        values = achieved_values(self, main)
        return Evaluation(
            protocol.replace(values),
            (dummy_count(args, tr) + spokes * partitions) * tr,
            rf_layout=RfLayout.from_sequence(main),
            grad_layout=GradLayout.from_repetitions(
                [GradRepetition.from_sequence(main, "main", values[UIParam.TR])]
            ),
            sequence=main,
            pixel_bandwidth=pixel_bandwidth(main),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        return gre_stack_of_stars3d(system, **args)
