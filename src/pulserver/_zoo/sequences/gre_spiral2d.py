"""pypulseqpp's 2D spiral gradient echo bound to the scanner UI.

One shot, in play order: the slice-selective excitation; the spiral
interleaf with its rewinder; the slice spoiler; the wait to the next shot. Each
interleaf is its own waveform, built before the loop. The shots of the slices
in a packet fill one TR.
"""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_spiral2D_sequence import gre_spiral2d

from pulserver.design import (
    DropdownFloat,
    Evaluation,
    GradLayout,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam, UserKey
from pulserver.tools import (
    achieved_values,
    dummy_count,
    pixel_bandwidth,
    slice_packets,
)

#: The directions a readout turned about the slice axis is designed in: the
#: physical axis an oblique prescription puts most of a readout on reads, of
#: the nearest of them, the cosine of half their spacing, within 2 %.
_DIRECTIONS = 8


class GreSpiral2D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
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
            default=20.0,
            unit="ms",
            scale=1e-3,
            range_min=5.0,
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
        UIParam.NSLICES: TypeInInt("n_slices", default=1, range_min=1, range_max=64),
        UIParam.SLICE_SPACING: TypeInFloat(
            "slice_spacing",
            default=0.0,
            unit="mm",
            scale=1e-3,
            range_min=0.0,
            range_max=100.0,
            range_incr=0.1,
        ),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UserKey.USER0: TypeInInt(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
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
        # A shot plays one slice, and the shots of a packet fill one TR. One slice is
        # designed at the shortest TR, its interleaves in a few directions: the shot,
        # the values it achieves and the largest encode the scan plays. The scan time
        # follows from the interleaves and from the packets the slices are dealt into.
        args = protocol.arguments
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        interleaves = len(range(0, args["n_shots"], args["ry"]))
        one = dict(args)
        one["n_dummy"] = 0
        one["n_slices"] = 1
        one["tr"] = None
        one["ry"] = max(1, args["n_shots"] // _DIRECTIONS)
        shot = gre_spiral2d(system, **one)
        duration = shot.definitions["TR"][0]
        raster = system.block_duration_raster
        if (
            args["tr"] is not None
            and pp.round_to_raster(args["tr"] - duration, raster) < 0
        ):
            raise ValueError(
                f"the requested TR of {args['tr'] * 1e3:.3f} ms is shorter than the "
                f"{duration * 1e3:.3f} ms one slice takes"
            )
        sizes, cycles = slice_packets(args["n_slices"], args["tr"], duration, raster)
        tr, per_tr = max(cycles), max(sizes)
        values = achieved_values(self, shot)
        values[UIParam.TR] = tr
        return Evaluation(
            protocol.replace(values),
            (dummy_count(args, tr) + interleaves) * sum(cycles),
            rf_layout=RfLayout.from_sequence(shot, copies=per_tr, period=tr),
            grad_layout=GradLayout.from_sequence(shot, tr, copies=per_tr),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        if self.options["variable_density"]:
            args["density"] = "variable"
        else:
            args["density"] = "constant"
        return gre_spiral2d(system, **args)
