"""pypulseqpp's 3D MPRAGE on a stack of spirals bound to the scanner UI, its partitions counted by the number of slices.

One inversion shot, in play order: the inversion pulse; its spoiler; the
wait to the first excitation; a train of excitations, each followed by a spiral
interleaf with its partition encode and the partition rewinder; the recovery to
the next inversion.
"""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.mprage_stack_of_spirals3D_sequence import (
    mprage_stack_of_spirals3d,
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
    declare_option,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved_values,
    edge_arguments,
    pixel_bandwidth,
)

#: Variable-density spirals: adds how much sparser the periphery is sampled
#: than the centre as a user entry.
VARIABLE_DENSITY = declare_option(
    "variable_density", False, user=42, label="Variable density"
)
DENSITY = "variable" if VARIABLE_DENSITY else "constant"


#: Every partition plays the same in-plane readouts, so that the
#: reconstruction can Fourier transform along the partitions first.
PARTITION_ANGLE_SHIFT = "none"


class MprageStackOfSpirals3D(SequencePlugin):
    app = mprage_stack_of_spirals3d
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
        UIParam.user_name(7): Description("Line spacing (inner TR), 0 the shortest"),
        UIParam.user_value(7): FloatParam(
            "esp", default=0.0, unit="ms", scale=0.001, range_max=100.0, range_incr=0.01
        ),
        UIParam.NEX: AveragesParam(),
    }
    if VARIABLE_DENSITY:
        protocol |= {
            UIParam.user_name(12): Description("Periphery undersampling"),
            UIParam.user_value(12): FloatParam(
                "periphery_undersampling", range_min=1.0, range_max=8.0, range_incr=0.1
            ),
        }

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, the wait that puts the
        # first excitation at the inversion time, the interleafs of one partition
        # and the recovery to the TR. The shot of the centre partition is
        # designed at the shortest TR; every partition's shot plays its
        # timing, its RF and, but for the partition encode, its gradients.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        args["density"] = DENSITY
        if args["esp"] == 0:
            args["esp"] = None
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_z"],
            args["rz"],
            args["n_acs_z"],
            partial_fourier=args["partial_fourier_z"],
        )
        partitions = len(calibrating) + len(imaging)
        one = {"n_dummy": 0, "tr": None} | edge_arguments(args, "z")
        shot = mprage_stack_of_spirals3d(system, **(args | one))
        raster = system.block_duration_raster
        # The shot lasts until its last excitation has been played out, and
        # then the recovery of at least one raster.
        body = shot.definitions["TR"][0] - raster
        tr = body + raster if args["tr"] is None else args["tr"]
        if tr - body < raster - 1e-9:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{(body + raster) * 1e3:.3f} ms one shot takes"
            )
        repetition = body + pp.round_to_raster(tr - body, raster)
        return Evaluation(
            protocol.replace(achieved_values(self, shot) | {UIParam.TR: repetition}),
            (args["n_dummy"] + partitions) * repetition,
            rf_layout=RfLayout.from_sequence(shot, period=repetition),
            grad_layout=GradLayout.from_repetitions(
                [GradRepetition.from_sequence(shot, "main", repetition)]
            ),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        args["density"] = DENSITY
        if args["esp"] == 0:
            args["esp"] = None
        return mprage_stack_of_spirals3d(system, **args)
