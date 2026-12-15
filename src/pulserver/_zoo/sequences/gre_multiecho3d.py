"""pypulseqpp's 3D multi-echo gradient echo bound to the scanner UI, its partitions counted by the number of slices.

One TR, in play order: the slab-selective excitation; the read prephaser with
the phase and partition encodes; the echoes, each a readout followed by the
read gradient to the next echo; the spoiler with both rewinders after the last
echo.
"""

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.gre_multiecho3D_sequence import (
    Sampling,
    gre_multiecho3d,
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
    set_recon_parameters,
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
    dummy_count,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: Views outside the calibration region, by the value of the ``sampling``
#: option: ``"lattice"``, the CAIPIRINHA lattice, or ``"poisson"``, a
#: variable-density Poisson-disc draw at the undersampling ``ry * rz``, for the
#: compressed-sensing ``pics`` solve.
SAMPLINGS = tuple(choice.value for choice in Sampling)

#: The object the ``qsm`` reconstruction maps, chosen by the ``qsm_anatomy`` option, each with T2* and SWI:
#: ``"phantom"`` (a MEDI+0 QSM of the whole object), ``"brain"`` (QSM in the
#: brain and DECOMPOSE) or ``"body"``. The sequence states its index among
#: these in its ``QsmAnatomy`` definition, which reaches the reconstruction in
#: the MRD header.
QSM_ANATOMIES = ("phantom", "brain", "body")


class GreMultiecho3D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.THREE_D,
        UIParam.EXCITATION: Dropdown("excitation", Excitation, default=Excitation.SLAB),
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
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
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=5.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.NUM_ECHOES: TypeInInt("n_echoes", default=4, range_min=1, range_max=16),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov_x",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NSLICES: TypeInInt("n_z", default=64, range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=2.0,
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
            "echo_spacing",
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
        UserKey.USER40: TypeInInt(
            "elliptical_sampling",
            range_min=0,
            range_max=1,
            default=1,
            description="Elliptical sampling: 0 off, 1 on",
        ),
        # Monopolar echo train, each echo rewound; bipolar, with even echoes
        # read backwards, otherwise.
        UserKey.USER41: TypeInInt(
            "flyback",
            range_min=0,
            range_max=1,
            default=1,
            reload=True,
            description="Flyback: 0 off, 1 on",
        ),
        UserKey.USER12: TypeInInt(
            "sampling",
            range_min=0,
            range_max=len(SAMPLINGS) - 1,
            default=SAMPLINGS.index("lattice"),
            reload=True,
            description="View sampling: 0 lattice, 1 poisson",
        ),
        UserKey.USER13: TypeInInt(
            "qsm_anatomy",
            range_min=0,
            range_max=len(QSM_ANATOMIES) - 1,
            default=0,
            reload=True,
            description="QSM anatomy: 0 phantom, 1 brain, 2 body",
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
        # A TR plays one view. The centre and edge views of both phase-encoding axes are
        # designed: the TR, the values it achieves and the largest encodes the scan
        # plays. The scan time counts the views, the wave-free calibration views among
        # them under the wave.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["flyback"] = bool(self.options["flyback"])
        args["sampling"] = SAMPLINGS[self.options["sampling"]]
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
        if self.options["wave"]:
            views = 2 * calibrating + imaging
        else:
            views = calibrating + imaging
        # Worst case: the centre and edge views of both phase-encoding axes (the
        # largest phase encodes), without dummy scans, calibration views, partial
        # Fourier or CAIPI shift.
        one = dict(args)
        one["n_dummy"] = 0
        one["ry"] = max(1, args["n_y"] // 2)
        one["n_acs_y"] = 0
        one["partial_fourier_y"] = 1.0
        one["rz"] = max(1, args["n_z"] // 2)
        one["n_acs_z"] = 0
        one["partial_fourier_z"] = 1.0
        one["caipi_shift"] = 0
        one["sampling"] = "lattice"
        main = gre_multiecho3d(system, **one)
        tr = main.definitions["TR"][0]
        scan_time = (dummy_count(args, tr) + views) * tr

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: main.definitions["TE"][0],
            UIParam.TR: tr,
            UIParam.BANDWIDTH: readout_bandwidth(main),
            UIParam.SLICE_THICKNESS: main.definitions["FOV"][2]
            / main.definitions["Matrix"][2],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(main),
            grad_layout=GradLayout.from_sequence(main, tr),
            sequence=main,
            pixel_bandwidth=pixel_bandwidth(main),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["flyback"] = bool(self.options["flyback"])
        args["sampling"] = SAMPLINGS[self.options["sampling"]]
        if args["echo_spacing"] == 0:
            args["echo_spacing"] = None
        designed = gre_multiecho3d(system, **args)
        main = designed if isinstance(designed, pp.Sequence) else designed[-1]
        set_recon_parameters(main, QsmAnatomy=self.options["qsm_anatomy"])
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        chain = designed if isinstance(designed, list) else [designed]
        return [noise, *chain]
