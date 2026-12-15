"""pypulseqpp's stack-of-spirals gradient echo bound to the scanner UI, its partitions counted by the number of slices.

One TR, in play order: the slab-selective excitation; the spiral interleaf
with its partition encode; the partition rewinder and spoiler.
"""

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.gre_stack_of_spirals3D_sequence import (
    gre_stack_of_spirals3d,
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
    dummy_count,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: The directions a readout turned about the slice axis is designed in: the
#: physical axis an oblique prescription puts most of a readout on reads, of
#: the nearest of them, the cosine of half their spacing, within 2 %.
_DIRECTIONS = 8


class GreStackOfSpirals3D(SequencePlugin):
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
            range_min=2.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: TypeInFloat(
            "fov", default=220.0, unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: TypeInInt(
            "n", default=128, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NUM_SHOTS: TypeInInt("n_shots", default=16, range_min=1, range_max=128),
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
        # A TR plays one interleaf. Interleaves in a few directions at the centre and
        # edge partitions are designed: the TR, the values it achieves and the largest
        # encodes the scan plays. The scan time counts the interleaves of every acquired
        # partition.
        args = protocol.arguments
        args["fov_z"] = args["n_z"] * args.pop("slice_thickness")
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        interleaves = len(range(0, args["n_shots"], args["ry"]))
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_z"],
            args["rz"],
            args["n_acs_z"],
            partial_fourier=args["partial_fourier_z"],
        )
        partitions = len(calibrating) + len(imaging)
        # Worst case: interleaves in a few directions at the centre and edge
        # partitions, without dummy scans, calibration partitions or partial Fourier.
        one = dict(args)
        one["n_dummy"] = 0
        one["rz"] = max(1, args["n_z"] // 2)
        one["n_acs_z"] = 0
        one["partial_fourier_z"] = 1.0
        one["ry"] = max(1, args["n_shots"] // _DIRECTIONS)
        main = gre_stack_of_spirals3d(system, **one)
        tr = main.definitions["TR"][0]
        scan_time = (dummy_count(args, tr) + interleaves * partitions) * tr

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
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        main = gre_stack_of_spirals3d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]
