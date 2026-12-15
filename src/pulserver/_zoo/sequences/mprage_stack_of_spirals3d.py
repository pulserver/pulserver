"""pypulseqpp's 3D MPRAGE on a stack of spirals bound to the scanner UI, its partitions counted by the number of slices.

One inversion shot, in play order: the inversion pulse; its spoiler; the
wait to the first excitation; a train of excitations, each followed by a spiral
interleaf with its partition encode and the partition rewinder; the recovery to
the next inversion.
"""

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.mprage_stack_of_spirals3D_sequence import (
    mprage_stack_of_spirals3d,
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
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: Every partition plays the same in-plane readouts, so that the
#: reconstruction can Fourier transform along the partitions first.
PARTITION_ANGLE_SHIFT = "none"


class MprageStackOfSpirals3D(SequencePlugin):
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
            default=2300.0,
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
            "fov", default=256.0, unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: TypeInInt(
            "n", default=256, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NUM_SHOTS: TypeInInt("n_shots", default=16, range_min=1, range_max=128),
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
        UserKey.USER3: TypeInFloat(
            "partial_fourier_z",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier z",
        ),
        UserKey.USER5: TypeInInt(
            "n_acs_z", default=16, range_min=0, range_max=128, description="ACS lines z"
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
        # Variable-density spirals add how much sparser the periphery is
        # sampled than the centre as a user entry.
        UserKey.USER42: TypeInInt(
            "variable_density",
            range_min=0,
            range_max=1,
            default=0,
            reload=True,
            description="Variable density: 0 off, 1 on",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def protocol_entries(self, options):
        entries = dict(self.protocol)
        if options["variable_density"]:
            entries[UserKey.USER12] = TypeInFloat(
                "periphery_undersampling",
                default=2.0,
                range_min=1.0,
                range_max=8.0,
                range_incr=0.1,
                description="Periphery undersampling",
            )
        return entries

    def evaluate(self, system, protocol):
        # A TR is one inversion shot: the inversion, the wait that puts the
        # first excitation at the inversion time, the interleafs of one partition
        # and the recovery to the TR. The shot of the centre partition is
        # designed at the shortest TR; every partition's shot plays its
        # timing, its RF and, but for the partition encode, its gradients.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        if args["esp"] == 0:
            args["esp"] = None
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_z"],
            args["rz"],
            args["n_acs_z"],
            partial_fourier=args["partial_fourier_z"],
        )
        partitions = len(calibrating) + len(imaging)
        # Worst case: the centre partition at its shortest TR, without dummy
        # shots, calibration partitions or partial Fourier.
        one = dict(args)
        one["n_dummy"] = 0
        one["tr"] = None
        one["rz"] = max(1, args["n_z"] // 2)
        one["n_acs_z"] = 0
        one["partial_fourier_z"] = 1.0
        shot = mprage_stack_of_spirals3d(system, **one)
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
        scan_time = (args["n_dummy"] + partitions) * repetition

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(shot)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: shot.definitions["TE"][0],
            UIParam.TR: repetition,
            UIParam.BANDWIDTH: readout_bandwidth(shot),
            UIParam.SLICE_THICKNESS: shot.definitions["FOV"][2]
            / shot.definitions["Matrix"][2],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(shot, period=repetition),
            grad_layout=GradLayout.from_sequence(shot, repetition),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        args["partition_angle_shift"] = PARTITION_ANGLE_SHIFT
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        if args["esp"] == 0:
            args["esp"] = None
        main = mprage_stack_of_spirals3d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]
