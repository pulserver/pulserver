"""pypulseqpp's 2D spiral gradient echo bound to the scanner UI."""

import functools

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_spiral2D_sequence import gre_spiral2d

from pulserver.design import (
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
    OPTIONS,
    OWN,
    achieved,
    arguments,
    dummies,
    grad_repetition,
    packets,
    rf_layout,
    turned,
    user_entries,
)

#: Variable-density spirals: adds how much sparser the periphery is sampled
#: than the centre as a user entry.
VARIABLE_DENSITY = option("variable_density", False, **OPTIONS["variable_density"])


class GreSpiral2D(SequencePlugin):
    app = functools.partial(
        gre_spiral2d, density="variable" if VARIABLE_DENSITY else "constant"
    )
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
    }
    if VARIABLE_DENSITY:
        protocol |= {
            UIParam.user_name(OWN): Description("Periphery undersampling"),
            UIParam.user_value(OWN): FloatParam(
                "periphery_undersampling", range_min=1.0, range_max=8.0, range_incr=0.1
            ),
        }

    protocol |= user_entries(app, protocol)

    def evaluate(self, system, protocol):
        # A shot plays one slice, and the shots of a packet fill one TR. One slice is
        # designed at the shortest TR, its interleaves in a few directions: the shot,
        # the values it achieves and the largest encode the scan plays. The scan time
        # follows from the interleaves and from the packets the slices are dealt into.
        a = arguments(self, protocol)
        interleaves = len(range(0, a["n_shots"], a["ry"]))
        one = {"n_dummy": 0, "n_slices": 1, "tr": None, "ry": turned(a["n_shots"])}
        shot = self.app(system, **(protocol.arguments | one))
        duration = shot.definitions["TR"][0]
        raster = system.block_duration_raster
        if a["tr"] is not None and pp.round_to_raster(a["tr"] - duration, raster) < 0:
            raise ValueError(
                f"the requested TR of {a['tr'] * 1e3:.3f} ms is shorter than the "
                f"{duration * 1e3:.3f} ms one slice takes"
            )
        sizes, cycles = packets(a["n_slices"], a["tr"], duration, raster)
        tr, per_tr = max(cycles), max(sizes)
        return Evaluation(
            protocol.replace(achieved(self, shot) | {UIParam.TR: tr}),
            (dummies(a, tr) + interleaves) * sum(cycles),
            rf_layout=rf_layout(shot, scaled=True, copies=per_tr, period=tr),
            grad_layout=GradLayout.of(
                [grad_repetition(shot, "main", tr, copies=per_tr, control=UIParam.TR)]
            ),
            sequence=shot,
        )
