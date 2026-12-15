"""pypulseqpp's 3D MPRAGE bound to the scanner UI, its partitions counted by the number of slices.

One inversion shot, in play order: the inversion pulse; its spoiler; the
wait to the first excitation; a train of excitations, each followed by the read
prephaser with the phase and partition encodes, the readout and the spoiler with
both rewinders; the recovery to the next inversion.
"""

import math

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.mprage3D_sequence import (
    SHUFFLE_SEED,
    Ordering,
    mprage3d,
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
    heaviest_encoding,
    pixel_bandwidth,
)

#: Wave-CAIPI: sinusoidal gradients on the phase- and partition-encoding axes
#: during each readout, the calibration region acquired first without them;
#: adds their amplitude and cycles as user entries.
WAVE = declare_option("wave", False, user=37, label="Wave-CAIPI")

#: Order of the views in the trains: ``"radial"``, angular wedges of the
#: CAIPIRINHA lattice read centre-out, or ``"shuffling"``, Poisson-disc views
#: in random order for a time-resolved reconstruction.
ORDERING = declare_option(
    "ordering",
    "radial",
    choices=tuple(choice.value for choice in Ordering),
    user=39,
    label="View order",
)


class Mprage3D(SequencePlugin):
    app = mprage3d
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
            "fov_x", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.PHASE_FOV: FloatParam(
            "fov_y", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n_x", range_min=32, range_max=512, range_incr=2),
        UIParam.NY: IntParam("n_y", range_min=32, range_max=512, range_incr=2),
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
        UIParam.user_name(1): Description("Partial echo"),
        UIParam.user_value(1): FloatParam(
            "partial_fourier_x", range_min=0.75, range_max=1.0, range_incr=0.01
        ),
        UIParam.user_name(2): Description("Partial Fourier y"),
        UIParam.user_value(2): FloatParam(
            "partial_fourier_y", range_min=0.75, range_max=1.0, range_incr=0.01
        ),
        UIParam.user_name(3): Description("Partial Fourier z"),
        UIParam.user_value(3): FloatParam(
            "partial_fourier_z", range_min=0.75, range_max=1.0, range_incr=0.01
        ),
        UIParam.user_name(4): Description("ACS lines y"),
        UIParam.user_value(4): IntParam("n_acs_y", range_min=0, range_max=128),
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
        UIParam.user_name(9): Description("CAIPI shift"),
        UIParam.user_value(9): IntParam("caipi_shift", range_min=0, range_max=3),
        UIParam.NEX: AveragesParam(),
    }

    if WAVE:
        protocol |= {
            UIParam.user_name(10): Description("Wave amplitude"),
            UIParam.user_value(10): FloatParam(
                "wave_amplitude",
                unit="mT/m",
                scale=0.001,
                range_min=0.5,
                range_max=40.0,
                range_incr=0.1,
                default=6.0,
            ),
            UIParam.user_name(11): Description("Wave cycles"),
            UIParam.user_value(11): IntParam(
                "wave_cycles", range_min=1, range_max=32, default=8
            ),
        }

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, then a train of one
        # excitation per view. Every train holds as many views as a line has
        # at the undersampling, and the views fill whole trains, so the scan
        # plays a shot per train after the dummy shots and, under the wave,
        # the wave-free trains of the calibration region. The design of one
        # partition's lattice without calibration fills exactly one train.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["ordering"] = ORDERING
        if args["esp"] == 0:
            args["esp"] = None
        length = math.ceil(args["n_y"] / args["ry"])
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (args["n_y"], args["n_z"]),
            (args["ry"], args["rz"]),
            (args["n_acs_y"], args["n_acs_z"]),
            caipi_shift=args["caipi_shift"],
            partial_fourier=(args["partial_fourier_y"], args["partial_fourier_z"]),
            elliptical=True,
            sampling="poisson" if args["ordering"] == "shuffling" else "lattice",
            train_length=length,
        )
        trains = math.ceil((calibrating + imaging) / length)
        references = 0
        if WAVE:
            references = math.ceil(calibrating / length)
        one = {
            "n_dummy": 0,
            "ordering": "radial",
            "rz": args["n_z"],
            "n_acs_y": 0,
            "n_acs_z": 0,
            "caipi_shift": 0,
        }
        shot = mprage3d(system, **(args | one))
        # The shot plays every line of the centre partition. Its gradients
        # are bounded by shots of the centre and edge lines at the centre and
        # edge partitions, which are short: they are the representative
        # sequence, and take less to check than the shot.
        edge_args = dict(args)
        edge_args.update(one)
        edge_args.update(edge_arguments(args, "y", "z"))
        edges = mprage3d(system, **edge_args)
        # The gradient layout states the heaviest shot of the scan: the
        # shot's encodes rescaled to the views of the heaviest train.
        heaviest = heaviest_encoding(
            shot,
            lambda: _trains(args, length),
            args["n_y"],
            args["n_z"],
            encodes=(-1, 1),
            units_from=(edges,),
            key=repr(("mprage3d", length, *(args[name] for name in _SAMPLING))),
        )
        return Evaluation(
            protocol.replace(achieved_values(self, shot)),
            (args["n_dummy"] + references + trains) * shot.definitions["TR"][0],
            rf_layout=RfLayout.from_sequence(shot),
            grad_layout=GradLayout.from_repetitions(
                [
                    GradRepetition.from_sequence(
                        heaviest, "main", shot.definitions["TR"][0]
                    )
                ]
            ),
            sequence=edges,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["ordering"] = ORDERING
        if args["esp"] == 0:
            args["esp"] = None
        return mprage3d(system, **args)


#: The arguments the views of the trains depend on.
_SAMPLING = (
    "n_y",
    "n_z",
    "ry",
    "rz",
    "n_acs_y",
    "n_acs_z",
    "caipi_shift",
    "partial_fourier_y",
    "partial_fourier_z",
    "ordering",
)


def _trains(args, length):
    """Return the views of every shot of the scan, as the design deals them."""
    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (args["n_y"], args["n_z"]),
        (args["ry"], args["rz"]),
        (args["n_acs_y"], args["n_acs_z"]),
        caipi_shift=args["caipi_shift"],
        partial_fourier=(args["partial_fourier_y"], args["partial_fourier_z"]),
        elliptical=True,
        elliptical_acs=args.get("elliptical_acs", False),
        sampling="poisson" if args["ordering"] == "shuffling" else "lattice",
        seed=SHUFFLE_SEED,
        train_length=length,
    )
    views = set(calibrating)
    views.update(imaging)
    ordering = "radial"
    if args["ordering"] == "shuffling":
        ordering = "complementary"
    return pp.make_view_trains(
        sorted(views), (args["n_y"], args["n_z"]), length, ordering, seed=SHUFFLE_SEED
    )
