"""pypulseqpp's 2D spiral gradient echo bound to the scanner UI."""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_spiral2D_sequence import gre_spiral2d

from pulserver.design import (
    AveragesParam,
    Description,
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    SequencePlugin,
    StatedParam,
    TimeParam,
    option,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved,
    dummies,
    grad_repetition,
    pixel_bandwidth,
    rf_layout,
)
from pulserver.tools._evaluation import first_readout, packets, turned
from pulserver.tools._user import OPTIONS, OWN

#: Variable-density spirals: adds how much sparser the periphery is sampled
#: than the centre as a user entry.
VARIABLE_DENSITY = option("variable_density", False, **OPTIONS["variable_density"])
DENSITY = "variable" if VARIABLE_DENSITY else "constant"


class GreSpiral2D(SequencePlugin):
    app = gre_spiral2d
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.TWO_D),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80000, presets={TEPreset.MINIMUM: None}
        ),
        UIParam.TR: TimeParam(
            "tr", range_min=5000, range_max=5_000_000, presets={TRPreset.MINIMUM: None}
        ),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=1e3, range_max=1e6
        ),
        UIParam.FOV: FloatParam(
            "fov", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n", range_min=32, range_max=512, range_incr=2),
        UIParam.NUM_SHOTS: IntParam("n_shots", range_min=1, range_max=128),
        UIParam.NSLICES: IntParam("n_slices", range_min=1, range_max=64),
        UIParam.SLICE_SPACING: FloatParam(
            "slice_spacing",
            unit="mm",
            scale=1e-3,
            range_min=0.0,
            range_max=100.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness", unit="mm", scale=1e-3, range_min=1.0, range_max=20.0
        ),
        UIParam.user_name(0): Description("Dummy scans, -1 until steady state"),
        UIParam.user_value(0): IntParam(
            "n_dummy", range_min=-1, range_max=4096, automatic=-1
        ),
        UIParam.NEX: AveragesParam(),
    }
    if VARIABLE_DENSITY:
        protocol |= {
            UIParam.user_name(OWN): Description("Periphery undersampling"),
            UIParam.user_value(OWN): FloatParam(
                "periphery_undersampling", range_min=1.0, range_max=8.0, range_incr=0.1
            ),
        }

    def evaluate(self, system, protocol):
        # A shot plays one slice, and the shots of a packet fill one TR. One slice is
        # designed at the shortest TR, its interleaves in a few directions: the shot,
        # the values it achieves and the largest encode the scan plays. The scan time
        # follows from the interleaves and from the packets the slices are dealt into.
        args = protocol.arguments
        args["density"] = DENSITY
        interleaves = len(range(0, args["n_shots"], args["ry"]))
        one = {"n_dummy": 0, "n_slices": 1, "tr": None, "ry": turned(args["n_shots"])}
        shot = gre_spiral2d(system, **(args | one))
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
        sizes, cycles = packets(args["n_slices"], args["tr"], duration, raster)
        tr, per_tr = max(cycles), max(sizes)
        return Evaluation(
            protocol.replace(achieved(self, shot) | {UIParam.TR: tr}),
            (dummies(args, tr) + interleaves) * sum(cycles),
            rf_layout=rf_layout(shot, copies=per_tr, period=tr),
            grad_layout=GradLayout.of(
                [grad_repetition(shot, "main", tr, copies=per_tr)]
            ),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(*first_readout(shot)),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["density"] = DENSITY
        return gre_spiral2d(system, **args)
