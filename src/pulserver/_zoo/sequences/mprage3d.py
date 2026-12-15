"""pypulseqpp's 3D MPRAGE bound to the scanner UI, its partitions counted by the number of slices.

One inversion shot, in play order: the inversion pulse; its spoiler; the
wait to the first excitation; a train of excitations, each followed by the read
prephaser with the phase and partition encodes, the readout and the spoiler with
both rewinders; the recovery to the next inversion.
"""

import math

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.mprage3D_sequence import (
    SHUFFLE_SEED,
    Ordering,
    mprage3d,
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
    Excitation,
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
    UserKey,
)
from pulserver.tools import (
    heaviest_encoding,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: Order of the views in the trains, by the value of the ``ordering`` option:
#: ``"radial"``, angular wedges of the CAIPIRINHA lattice read centre-out, or
#: ``"shuffling"``, Poisson-disc views in random order for a time-resolved
#: reconstruction.
ORDERINGS = tuple(choice.value for choice in Ordering)


class Mprage3D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.THREE_D,
        UIParam.EXCITATION: Dropdown("excitation", Excitation, default=Excitation.SLAB),
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=9.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
            "te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=5000.0,
            unit="ms",
            scale=1e-3,
            range_min=100.0,
            range_max=20000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.PREP_TIME: TypeInFloat(
            "ti",
            default=900.0,
            unit="ms",
            scale=1e-3,
            range_min=50.0,
            range_max=5000.0,
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov_x",
            default=256.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=256.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=256, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=256, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NSLICES: TypeInInt("n_z", default=176, range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=1.0,
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.RZ: TypeInInt("rz", default=1, range_min=1, range_max=4),
        UserKey.USER0: TypeInInt(
            "n_dummy", default=1, range_max=4096, description="Dummy scans"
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
            description="Line spacing (inner TR), 0 the shortest",
        ),
        UserKey.USER9: TypeInInt(
            "caipi_shift",
            default=0,
            range_min=0,
            range_max=3,
            description="CAIPI shift",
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
        UserKey.USER39: TypeInInt(
            "ordering",
            range_min=0,
            range_max=len(ORDERINGS) - 1,
            default=0,
            reload=True,
            description="View order: 0 radial, 1 shuffling",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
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
        return entries

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, then a train of one
        # excitation per view. Every train holds as many views as a line has
        # at the undersampling, and the views fill whole trains, so the scan
        # plays a shot per train after the dummy shots and, under the wave,
        # the wave-free trains of the calibration region. The design of one
        # partition's lattice without calibration fills exactly one train.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["ordering"] = ORDERINGS[self.options["ordering"]]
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
        references = math.ceil(calibrating / length) if self.options["wave"] else 0
        one = dict(args)
        one["n_dummy"] = 0
        one["ordering"] = "radial"
        one["rz"] = args["n_z"]
        one["n_acs_y"] = 0
        one["n_acs_z"] = 0
        one["caipi_shift"] = 0
        shot = mprage3d(system, **one)
        # The shot plays every line of the centre partition. Its gradients
        # are bounded by shots of the centre and edge lines at the centre and
        # edge partitions, which are short: they are the representative
        # sequence, and take less to check than the shot.
        edge_args = dict(one)
        edge_args["ry"] = max(1, args["n_y"] // 2)
        edge_args["n_acs_y"] = 0
        edge_args["partial_fourier_y"] = 1.0
        edge_args["rz"] = max(1, args["n_z"] // 2)
        edge_args["n_acs_z"] = 0
        edge_args["partial_fourier_z"] = 1.0
        edge_args["caipi_shift"] = 0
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
        scan_time = (args["n_dummy"] + references + trains) * shot.definitions["TR"][0]

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(shot)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: shot.definitions["TE"][0],
            UIParam.TR: shot.definitions["TR"][0],
            UIParam.BANDWIDTH: readout_bandwidth(shot),
            UIParam.SLICE_THICKNESS: shot.definitions["FOV"][2]
            / shot.definitions["Matrix"][2],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(shot),
            grad_layout=GradLayout.from_sequence(heaviest, shot.definitions["TR"][0]),
            sequence=edges,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["ordering"] = ORDERINGS[self.options["ordering"]]
        if args["esp"] == 0:
            args["esp"] = None
        main = mprage3d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]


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
    views = sorted({*calibrating, *imaging})
    ordering = "radial"
    if args["ordering"] == "shuffling":
        ordering = "complementary"
    return pp.make_view_trains(
        views, (args["n_y"], args["n_z"]), length, ordering, seed=SHUFFLE_SEED
    )
