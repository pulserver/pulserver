"""pypulseqpp's 3D fast spin echo bound to the scanner UI, its partitions counted by the number of slices.

One echo train, in play order: the slab-selective excitation with the read
prephaser; then, per echo, the refocusing pulse at its flip in the train, the
phase and partition encodes, the readout and the encode rewinders.
"""

import dataclasses
import json
import math
from typing import NamedTuple

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.fse3D_sequence import (
    SHUFFLE_SEED,
    fse3d,
)

from pulserver.design import (
    Dropdown,
    DropdownFloat,
    Evaluation,
    GradLayout,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import (
    ConfigKey,
    Excitation,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    UserKey,
)
from pulserver.tools import (
    dummy_count,
    heaviest_encoding,
    imaging_readout,
    memoized,
    pixel_bandwidth,
    readout_bandwidth,
)

#: Order of the views in the trains, by the value of the ``ordering`` option:
#: ``"radial"``, angular wedges read centre-out at the TE echo; ``"shuffling"``,
#: Poisson-disc views in random order for a time-resolved reconstruction; or
#: ``"busse_radial"``, Busse's radial order, the centre of k-space at the first
#: acquired echo of every train, as a CUBE-like scan plays it. Indices are
#: released: a new choice goes last.
ORDERINGS = ("radial", "shuffling", "busse_radial")


class Fse3D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.THREE_D,
        # Costed under the SAR burst limits, as a product 3D FSE asks to be.
        ConfigKey.ENABLE_SAR_BURST_MODE: 1,
        UIParam.EXCITATION: Dropdown("excitation", Excitation, default=Excitation.SLAB),
        UIParam.TE: DropdownFloat(
            "busse_effective_te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=2.0,
            range_max=500.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=1800.0,
            unit="ms",
            scale=1e-3,
            range_min=10.0,
            range_max=10000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.ETL: TypeInInt("etl", default=45, range_min=1, range_max=256),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov_x",
            default=160.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=160.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=320, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=240, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NSLICES: TypeInInt("n_z", default=240, range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=160 / 240,
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.RZ: TypeInInt("rz", default=1, range_min=1, range_max=4),
        UserKey.USER0: TypeInInt(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER1: TypeInFloat(
            "partial_fourier_x",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial echo",
        ),
        UserKey.USER2: TypeInFloat(
            "partial_fourier_y",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier y",
        ),
        UserKey.USER3: TypeInFloat(
            "partial_fourier_z",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier z",
        ),
        UserKey.USER4: TypeInInt(
            "n_acs_y", default=24, range_min=0, range_max=128, description="ACS lines y"
        ),
        UserKey.USER5: TypeInInt(
            "n_acs_z", default=16, range_min=0, range_max=128, description="ACS lines z"
        ),
        UserKey.USER6: TypeInFloat(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UserKey.USER7: TypeInFloat(
            "esp",
            default=0.0,
            unit="ms",
            scale=0.001,
            range_max=100.0,
            range_incr=0.01,
            description="Echo spacing, 0 the shortest",
        ),
        UserKey.USER9: TypeInInt(
            "caipi_shift",
            default=0,
            range_min=0,
            range_max=3,
            description="CAIPI shift",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
        UserKey.USER39: TypeInInt(
            "ordering",
            range_min=0,
            range_max=len(ORDERINGS) - 1,
            default=0,
            reload=True,
            description="View order: 0 radial, 1 shuffling, 2 busse radial",
        ),
        # Wave-CAIPI plays sinusoidal gradients on the phase- and
        # partition-encoding axes during each readout, the calibration region
        # acquired first without them; it adds their amplitude and cycles as
        # user entries.
        UserKey.USER37: TypeInInt(
            "wave",
            range_min=0,
            range_max=1,
            default=0,
            reload=True,
            description="Wave-CAIPI: 0 off, 1 on",
        ),
        UIParam.FLIP: TypeInFloat(
            "busse_maximum_angle_deg",
            unit="deg",
            range_min=60.0,
            range_max=179.0,
            default=120.0,
        ),
        UserKey.USER14: TypeInFloat(
            "busse_minimum_angle_deg",
            default=25.0,
            unit="deg",
            range_min=1.0,
            range_max=90.0,
            description="Busse minimum flip",
        ),
        UserKey.USER15: TypeInFloat(
            "busse_centre_angle_deg",
            default=70.0,
            unit="deg",
            range_min=2.0,
            range_max=178.0,
            description="Busse centre flip",
        ),
        UserKey.USER16: TypeInInt(
            "busse_startup_echoes",
            default=6,
            range_min=0,
            range_max=32,
            description="Busse startup echoes",
        ),
        UserKey.USER17: TypeInInt(
            "busse_centre_echo",
            default=-1,
            range_min=-1,
            range_max=255,
            automatic=-1,
            description="Busse centre acquired echo, -1 midpoint",
        ),
        # User entry 18 is left free so that stored protocols keep their
        # indices.
        UserKey.USER19: TypeInFloat(
            "crusher_cycles",
            range_min=0.0,
            range_max=8.0,
            default=0.5,
            description="Read-axis crusher cycles",
        ),
    }

    def protocol_entries(self, options):
        entries = dict(self.protocol)
        if options["wave"]:
            entries[UserKey.USER10] = TypeInFloat(
                "wave_amplitude",
                unit="mT/m",
                scale=0.001,
                range_min=0.5,
                range_max=40.0,
                range_incr=0.1,
                default=6.0,
                description="Wave amplitude",
            )
            entries[UserKey.USER11] = TypeInInt(
                "wave_cycles",
                range_min=1,
                range_max=32,
                default=8,
                description="Wave cycles",
            )
        # The busse radial order acquires the centre at the first echo.
        if ORDERINGS[options["ordering"]] == "busse_radial":
            entries[UserKey.USER17] = dataclasses.replace(
                entries[UserKey.USER17], default=0
            )
        return entries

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
        ordering = ORDERINGS[self.options["ordering"]]
        args["busse_optimize"] = ordering != "shuffling"
        args["ordering"] = ordering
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
        bounding["ry"] = max(1, args["n_y"] // 2)
        bounding["n_acs_y"] = 0
        bounding["partial_fourier_y"] = 1.0
        bounding["rz"] = max(1, args["n_z"] // 2)
        bounding["n_acs_z"] = 0
        bounding["partial_fourier_z"] = 1.0
        bounding["caipi_shift"] = 0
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
        references = math.ceil(calibrating / args["etl"]) if self.options["wave"] else 0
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
        scan_time = (dummy_count(args, tr) + references + trains) * tr

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(train)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: found.te,
            UIParam.TR: train.definitions["TR"][0],
            UIParam.BANDWIDTH: readout_bandwidth(train),
            UIParam.SLICE_THICKNESS: train.definitions["FOV"][2]
            / train.definitions["Matrix"][2],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            sequence=representative,
            rf_layout=_busse_layout(train, tr, found.rms_deg),
            grad_layout=GradLayout.from_sequence(heaviest, tr),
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
        ordering = ORDERINGS[self.options["ordering"]]
        args["busse_optimize"] = ordering != "shuffling"
        args["ordering"] = ordering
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
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        chain = designed if isinstance(designed, list) else [designed]
        return [noise, *chain]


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
    sampled = sorted({*calibrating, *imaging})
    ordering = "pclo"
    if args["ordering"] == "shuffling":
        ordering = "complementary"
        centre_echo = None
    elif args["ordering"] == "busse_radial":
        ordering = "centric"
        centre_echo = None
    trains = pp.make_view_trains(
        sampled,
        (n_y, n_z),
        etl,
        ordering,
        center_echo=centre_echo,
        seed=SHUFFLE_SEED,
        pad=True,
    )
    startup = [None] * args["busse_startup_echoes"]
    return [startup + train for train in trains]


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
    definitions, definition = instances.definitions, np.asarray(instances.definition)
    amplitude = np.asarray(instances.amplitude, dtype=float).copy()
    refocusing = np.flatnonzero(
        [definitions[d].use == "refocusing" for d in definition]
    )
    peak = amplitude[refocusing[1:]].max(initial=0.0)
    flips = np.array([definitions[d].flip_deg for d in definition[refocusing]])
    amplitude[refocusing] = rms_deg / flips
    if len(refocusing) > 1:
        amplitude[refocusing[1]] = peak
    kept = np.flatnonzero(amplitude != 0.0)
    return RfLayout(pp.RfInstances(definitions, definition[kept], amplitude[kept]), tr)
