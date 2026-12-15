"""pypulseqpp's 3D multi-echo gradient echo bound to the scanner UI, its partitions counted by the number of slices.

One TR, in play order: the slab-selective excitation; the read prephaser with
the phase and partition encodes; the echoes, each a readout followed by the
read gradient to the next echo; the spoiler with both rewinders after the last
echo.
"""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_multiecho3D_sequence import (
    Sampling,
    gre_multiecho3d,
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
    set_recon_parameters,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved_values,
    dummy_count,
    edge_arguments,
    pixel_bandwidth,
)

#: Wave-CAIPI: sinusoidal gradients on the phase- and partition-encoding axes
#: during each readout, the calibration region acquired first without them;
#: adds their amplitude and cycles as user entries.
WAVE = declare_option("wave", False, user=37, label="Wave-CAIPI")

#: Sample only the phase encodes inside the ky-kz ellipse.
ELLIPTICAL = declare_option("elliptical", True, user=40, label="Elliptical sampling")

#: Monopolar echo train, each echo rewound; bipolar, with even echoes read
#: backwards, otherwise.
FLYBACK = declare_option("flyback", True, user=41, label="Flyback")

#: Views outside the calibration region: ``"lattice"``, the CAIPIRINHA
#: lattice, or ``"poisson"``, a variable-density Poisson-disc draw at the
#: undersampling ``ry * rz``, for the compressed-sensing ``pics`` solve. This
#: plugin's own, at its first own user entry: the shared options fill user36
#: to user44, and user45 reaches no console entry on a GE scanner.
SAMPLING = declare_option(
    "sampling",
    "lattice",
    choices=tuple(choice.value for choice in Sampling),
    user=12,
    label="View sampling",
)

#: The object the ``qsm`` reconstruction maps, each with T2* and SWI:
#: ``"phantom"`` (a MEDI+0 QSM of the whole object), ``"brain"`` (QSM in the
#: brain and DECOMPOSE) or ``"body"``. The sequence states its index among
#: these in its ``QsmAnatomy`` definition, which reaches the reconstruction in
#: the MRD header.
QSM_ANATOMIES = ("phantom", "brain", "body")
QSM_ANATOMY = declare_option(
    "qsm_anatomy",
    "phantom",
    choices=QSM_ANATOMIES,
    user=13,
    label="QSM anatomy",
)


class GreMultiecho3D(SequencePlugin):
    app = gre_multiecho3d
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
            "tr", range_min=5000, range_max=5_000_000, presets={TRPreset.MINIMUM: None}
        ),
        UIParam.NUM_ECHOES: IntParam("n_echoes", range_min=1, range_max=16),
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
        UIParam.user_name(7): Description("Echo spacing, 0 the shortest"),
        UIParam.user_value(7): FloatParam(
            "echo_spacing",
            default=0.0,
            unit="ms",
            scale=0.001,
            range_max=100.0,
            range_incr=0.01,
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
        # A TR plays one view. The centre and edge views of both phase-encoding axes are
        # designed: the TR, the values it achieves and the largest encodes the scan
        # plays. The scan time counts the views, the wave-free calibration views among
        # them under the wave.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["elliptical_sampling"] = ELLIPTICAL
        args["flyback"] = FLYBACK
        args["sampling"] = SAMPLING
        if args["echo_spacing"] == 0:
            args["echo_spacing"] = None
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (args["n_y"], args["n_z"]),
            (args["ry"], args["rz"]),
            (args["n_acs_y"], args["n_acs_z"]),
            caipi_shift=args["caipi_shift"],
            partial_fourier=(args["partial_fourier_y"], args["partial_fourier_z"]),
            elliptical=args["elliptical_sampling"],
            sampling=args["sampling"],
        )
        views = calibrating + imaging
        if WAVE:
            views += calibrating
        one = {"n_dummy": 0} | edge_arguments(args, "y", "z")
        main = gre_multiecho3d(system, **(args | one))
        total = main.duration()[0]
        n_repetitions = max(1, round(total / main.definitions["TR"][0]))
        tr = total / n_repetitions
        values = achieved_values(self, main)
        return Evaluation(
            protocol.replace(values),
            (dummy_count(args, tr) + views) * tr,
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
        args["elliptical_sampling"] = ELLIPTICAL
        args["flyback"] = FLYBACK
        args["sampling"] = SAMPLING
        if args["echo_spacing"] == 0:
            args["echo_spacing"] = None
        designed = gre_multiecho3d(system, **args)
        main = designed if isinstance(designed, pp.Sequence) else designed[-1]
        set_recon_parameters(main, QsmAnatomy=QSM_ANATOMIES.index(QSM_ANATOMY))
        return designed
