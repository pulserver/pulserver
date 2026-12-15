"""pypulseqpp's 3D fast spin echo bound to the scanner UI, its partitions counted by the number of slices.

One echo train, in play order: the slab-selective excitation with the read
prephaser; then, per echo, the refocusing pulse at its flip in the train, the
phase and partition encodes, the readout and the encode rewinders.
"""

import json
import math
from typing import NamedTuple

import numpy as np
import pypulseqpp as pp
from pypulseqpp.sequences.sequence.fse3D_sequence import (
    SHUFFLE_SEED,
    fse3d,
)

from pulserver.design import (
    AveragesParam,
    ChoiceParam,
    ConfigParam,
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
from pulserver.protocol import (
    ConfigKey,
    Excitation,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
)
from pulserver.tools import (
    achieved_values,
    dummy_count,
    edge_arguments,
    heaviest_encoding,
    memoized,
    pixel_bandwidth,
)

#: Order of the views in the trains: ``"radial"``, angular wedges read
#: centre-out at the TE echo; ``"shuffling"``, Poisson-disc views in random
#: order for a time-resolved reconstruction; or ``"busse_radial"``, Busse's
#: radial order, the centre of k-space at the first acquired echo of every
#: train, as a CUBE-like scan plays it. Indices are released: a new choice
#: goes last.
ORDERINGS = ("radial", "shuffling", "busse_radial")
ORDERING = declare_option(
    "ordering", "radial", choices=ORDERINGS, user=39, label="View order"
)

#: Wave-CAIPI: sinusoidal gradients on the phase- and partition-encoding axes
#: during each readout, the calibration region acquired first without them;
#: adds their amplitude and cycles as user entries.
WAVE = declare_option("wave", False, user=37, label="Wave-CAIPI")


class Fse3D(SequencePlugin):
    app = fse3d
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.THREE_D),
        # Costed under the SAR burst limits, as a product 3D FSE asks to be.
        ConfigKey.ENABLE_SAR_BURST_MODE: ConfigParam(1),
        UIParam.EXCITATION: ChoiceParam(
            "excitation", Excitation, default=Excitation.SLAB
        ),
        UIParam.TE: TimeParam(
            "busse_effective_te",
            range_min=2000,
            range_max=500000,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=10000,
            range_max=10_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.ETL: IntParam("etl", range_min=1, range_max=256),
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
            default=160 / 240,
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
            "esp", default=0.0, unit="ms", scale=0.001, range_max=100.0, range_incr=0.01
        ),
        UIParam.user_name(9): Description("CAIPI shift"),
        UIParam.user_value(9): IntParam("caipi_shift", range_min=0, range_max=3),
        UIParam.NEX: AveragesParam(),
    }
    protocol |= {
        UIParam.FLIP: FloatParam(
            "busse_maximum_angle_deg",
            unit="deg",
            range_min=60.0,
            range_max=179.0,
            default=120.0,
        ),
        UIParam.user_name(14): Description("Busse minimum flip"),
        UIParam.user_value(14): FloatParam(
            "busse_minimum_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.user_name(15): Description("Busse centre flip"),
        UIParam.user_value(15): FloatParam(
            "busse_centre_angle_deg", unit="deg", range_min=2.0, range_max=178.0
        ),
        UIParam.user_name(16): Description("Busse startup echoes"),
        UIParam.user_value(16): IntParam(
            "busse_startup_echoes", range_min=0, range_max=32
        ),
        UIParam.user_name(17): Description("Busse centre acquired echo, -1 midpoint"),
        UIParam.user_value(17): IntParam(
            "busse_centre_echo",
            range_min=-1,
            range_max=255,
            automatic=-1,
            # The busse radial order acquires the centre at the first echo.
            default=0 if ORDERING == "busse_radial" else None,
        ),
    }
    # User entry 18 is left free so that stored protocols keep their
    # indices.
    protocol |= {
        UIParam.user_name(19): Description("Read-axis crusher cycles"),
        UIParam.user_value(19): FloatParam(
            "crusher_cycles", range_min=0.0, range_max=8.0, default=0.5
        ),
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

    # Busse's maximum angle is bound to FLIP; the constant train's angle is
    # not a choice.
    protocol.pop(UIParam.user_name(8), None)
    protocol.pop(UIParam.user_value(8), None)

    def evaluate(self, system, protocol):
        # A TR is one echo train. The design of the centre and edge views
        # plays one train of the full length at a constant refocusing angle,
        # the Busse train's maximum, which bounds its RF; its echoes at the
        # edges of k-space play the largest phase encodes of the scan, so its
        # gradients bound the scan's. The RF of a train does not depend on
        # the view order. The Busse angles are solved for on the centre view
        # alone, once per train under a warm server, to state the effective
        # TE and the RMS angle the RF layout plays, and to refuse a
        # prescription no train realizes.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        if args["esp"] == 0:
            args["esp"] = None
        args["te"] = None
        args["flip_modulation"] = "busse"
        args["busse_optimize"] = ORDERING != "shuffling"
        args["ordering"] = ORDERING
        _check_centre_first(args)
        radial = {"n_dummy": 0, "ordering": "radial"}
        centre = {"ry": args["n_y"], "rz": args["n_z"], "n_acs_y": 0, "n_acs_z": 0}

        # The angles depend on no TR: one solve serves every TR asked for.
        solved = dict(args)
        solved.update(radial)
        solved.update(centre)
        solved["busse_optimize"] = False
        solved["tr"] = None

        bounding = dict(args)
        bounding.update(radial)
        bounding.update(edge_arguments(args, "y", "z"))
        bounding.update(_bounding_train(args, args["busse_maximum_angle_deg"]))
        train, representative = _one_train(fse3d, system, bounding, args)
        tr = train.duration()[0]
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (args["n_y"], args["n_z"]),
            (args["ry"], args["rz"]),
            (args["n_acs_y"], args["n_acs_z"]),
            caipi_shift=args["caipi_shift"],
            partial_fourier=(args["partial_fourier_y"], args["partial_fourier_z"]),
            elliptical=True,
            sampling="poisson" if args["ordering"] == "shuffling" else "lattice",
            train_length=args["etl"],
        )
        # The views fill whole trains; dummies and, under the wave, the
        # wave-free trains of the calibration region play the same train.
        trains = math.ceil((calibrating + imaging) / args["etl"])
        references = 0
        if WAVE:
            references = math.ceil(calibrating / args["etl"])
        found = _solved_train(fse3d, system, solved)
        sampling = [args[name] for name in _SAMPLING]
        heaviest_key = repr(
            (
                "fse3d",
                found.centre_echo,
                args["etl"],
                args["busse_startup_echoes"],
                *sampling,
            )
        )
        # The gradient layout states the heaviest train of the scan: the
        # train's encodes rescaled to the views of the heaviest one.
        heaviest = heaviest_encoding(
            train,
            lambda: _trains(args, found.centre_echo),
            args["n_y"],
            args["n_z"],
            encodes=(-1, 1, 2),
            units_from=(representative,),
            key=heaviest_key,
        )
        values = achieved_values(self, train) | {UIParam.TE: found.te}
        return Evaluation(
            protocol.replace(values),
            (dummy_count(args, tr) + references + trains) * tr,
            sequence=representative,
            rf_layout=_busse_layout(train, tr, found.rms_deg),
            grad_layout=GradLayout.from_repetitions(
                [GradRepetition.from_sequence(heaviest, "main", tr)]
            ),
            echo_spacing=train.definitions["EchoSpacing"][0],
            pixel_bandwidth=pixel_bandwidth(train),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        if args["esp"] == 0:
            args["esp"] = None
        args["te"] = None
        args["flip_modulation"] = "busse"
        args["busse_optimize"] = ORDERING != "shuffling"
        args["ordering"] = ORDERING
        # The refocusing train is Busse's: prescribed pseudo-steady-state
        # angles from its minimum, centre and maximum angle, fitted with
        # blochsim for a narrow point-spread function. A shuffled scan
        # resolves every echo, so its train keeps the prescribed controls.
        if args["busse_optimize"]:
            # The fit runs on the CPU: the scanner host's card may be one
            # blochsim carries no kernels for, and a train the size of a
            # clinical protocol would cross blochsim's CUDA work threshold.
            from blochsim.sequence import execution_device

            with execution_device("cpu"):
                designed = fse3d(system, **args)
        else:
            designed = fse3d(system, **args)
        # Costed under the SAR burst limits, as ENABLE_SAR_BURST_MODE declares.
        main = designed if isinstance(designed, pp.Sequence) else designed[-1]
        main.set_definition(key="EnableSarBurstMode", value=1)
        return designed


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


def _trains(args, centre_echo):
    """Return the views of every train of the scan, startup echoes unencoded, as the design deals them."""
    n_y, n_z, etl = args["n_y"], args["n_z"], args["etl"]
    calibrating, imaging = pp.make_cartesian_plane_sampling(
        (n_y, n_z),
        (args["ry"], args["rz"]),
        (args["n_acs_y"], args["n_acs_z"]),
        caipi_shift=args["caipi_shift"],
        partial_fourier=(args["partial_fourier_y"], args["partial_fourier_z"]),
        elliptical=True,
        elliptical_acs=args.get("elliptical_acs", False),
        sampling="poisson" if args["ordering"] == "shuffling" else "lattice",
        seed=SHUFFLE_SEED,
        train_length=etl,
    )
    sampled = set(calibrating)
    sampled.update(imaging)
    ordering = "pclo"
    if args["ordering"] == "shuffling":
        ordering = "complementary"
        centre_echo = None
    elif args["ordering"] == "busse_radial":
        ordering = "centric"
        centre_echo = None
    trains = pp.make_view_trains(
        sorted(sampled),
        (n_y, n_z),
        etl,
        ordering,
        center_echo=centre_echo,
        seed=SHUFFLE_SEED,
        pad=True,
    )
    startup = [None] * args["busse_startup_echoes"]
    played = []
    for train in trains:
        played.append(startup + train)
    return played


def _check_centre_first(args):
    """Refuse a request the ``busse_radial`` view order cannot play, as the design refuses it.

    The order acquires the centre of k-space at the first acquired echo of
    every train, and ``fse3d`` refuses any other centre echo.

    Raises
    ------
    ValueError
        If ``args`` orders its views ``busse_radial`` and asks for another
        centre echo.
    """
    if args.get("ordering") == "busse_radial" and args.get("busse_centre_echo") != 0:
        raise ValueError(
            "the busse radial view order acquires the centre of k-space at "
            "the first echo: the centre acquired echo must be 0"
        )


def _bounding_train(args, peak_deg):
    """Return the arguments of the constant train of ``peak_deg`` pulses that stands for a Busse train.

    It plays as many refocusing pulses as the Busse train, its startup
    echoes among them, and lasts as long; its pulses and gradients differ
    from the Busse train's only in their angles, none of which exceeds
    ``peak_deg``.
    """
    return {
        "flip_modulation": "constant",
        "refocusing_angle_deg": peak_deg,
        "etl": args["etl"] + args["busse_startup_echoes"],
        "busse_centre_echo": None,
        "busse_effective_te": None,
        "busse_optimize": False,
    }


def _one_train(app, system, designed, args):
    """Return one echo train, and the representative sequence of the evaluation.

    One train holds the centre and edge views of ``designed`` where it has
    the echoes for them, and is then both. With fewer echoes the views take
    more than one train: those trains are the representative sequence, and
    the centre view alone, designed again, is the one train.
    """
    trains = app(system, **designed)
    if round(trains.duration()[0] / trains.definitions["TR"][0]) == 1:
        return trains, trains
    centre = dict(designed)
    centre["ry"] = args["n_y"]
    centre["rz"] = args["n_z"]
    return app(system, **centre), trains


class _SolvedTrain(NamedTuple):
    """The effective TE in s, the RMS refocusing angle in degrees, startup echoes included, and the acquired echo at the k-space centre."""

    te: float
    rms_deg: float
    centre_echo: int = 0


def _solved_train(app, system, designed):
    """Return what the Busse solve of the train ``designed`` gives, as the design finds it.

    The angles are those of the inverse solve without the fit
    (``busse_optimize`` off), whose RF energy bounds that of a fitted train;
    the TE is the contrast-equivalent ``EffectiveEchoTime``. A warm design
    server solves a train once for every evaluation of its protocol.

    Raises
    ------
    ValueError
        With the message of the design, where it refuses the prescription.
    """

    def solve():
        try:
            train = app(system, **designed)
        except (ValueError, AssertionError) as error:
            return {"refused": str(error) or type(error).__name__}
        definitions = train.definitions
        angles = np.asarray(definitions["RefocusingFlipAngles"], dtype=float)
        return {
            "te": float(definitions["EffectiveEchoTime"][0]),
            "rms_deg": float(np.sqrt(np.mean(np.square(angles)))),
            "centre_echo": int(definitions.get("BusseCentreEcho", [0])[0]),
        }

    design_key = sorted((name, repr(value)) for name, value in designed.items())
    system_key = sorted((name, repr(value)) for name, value in vars(system).items())
    key = json.dumps([design_key, system_key])
    kept = memoized("fse3d-busse-train", key, solve)
    if "refused" in kept:
        raise ValueError(kept["refused"])
    return _SolvedTrain(kept["te"], kept["rms_deg"], kept["centre_echo"])


def _busse_layout(train, tr, rms_deg):
    """Return the RF layout of a Busse train of ``rms_deg`` RMS angle, from its bounding train ``train``.

    Every refocusing pulse plays at ``rms_deg`` but the second, which plays
    at the bounding train's angle, so the layout states both the train's
    energy and its largest angle.
    """
    instances = RfLayout.from_sequence(train, period=tr).instances
    definitions = instances.definitions
    definition = np.asarray(instances.definition)
    amplitude = np.asarray(instances.amplitude, dtype=float).copy()

    is_refocusing = []
    for number in definition:
        is_refocusing.append(definitions[number].use == "refocusing")
    refocusing = np.flatnonzero(is_refocusing)

    flips = []
    for number in definition[refocusing]:
        flips.append(definitions[number].flip_deg)
    flips = np.array(flips)

    peak = amplitude[refocusing[1:]].max(initial=0.0)
    amplitude[refocusing] = rms_deg / flips
    if len(refocusing) > 1:
        amplitude[refocusing[1]] = peak
    kept = np.flatnonzero(amplitude != 0.0)
    return RfLayout(pp.RfInstances(definitions, definition[kept], amplitude[kept]), tr)
