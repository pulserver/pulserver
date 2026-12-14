"""pypulseqpp's 2D multi-echo gradient echo bound to the scanner UI."""

import functools

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre_multiecho2D_sequence import gre_multiecho2d

from pulserver.design import (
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
    achieved,
    arguments,
    axis_views,
    dummies,
    extremes,
    grad_repetition,
    packets,
    rf_layout,
    shortest_at_zero,
    user_entries,
)

#: Monopolar echo train, each echo rewound; bipolar, with even echoes read
#: backwards, otherwise.
FLYBACK = option("flyback", True, **OPTIONS["flyback"])


class GreMultiecho2D(SequencePlugin):
    app = functools.partial(
        shortest_at_zero(gre_multiecho2d, "echo_spacing"), flyback=FLYBACK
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
        UIParam.NSLICES: IntParam("n_slices", range_min=1, range_max=64),
        UIParam.SLICE_SPACING: FloatParam(
            "slice_spacing",
            unit="mm",
            scale=1e-3,
            range_min=0.0,
            range_max=100.0,
            range_incr=0.1,
        ),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness", unit="mm", scale=1e-3, range_min=1.0, range_max=20.0
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
    }

    protocol |= user_entries(app, protocol)

    def evaluate(self, system, protocol):
        # A shot plays one slice, and the shots of a packet fill one TR. One slice is
        # designed at the shortest TR, playing the centre line and the edge line of
        # k-space: the shot, the values it achieves and the largest encode the scan
        # plays. The scan time follows from the lines and from the packets the slices
        # are dealt into.
        a = arguments(self, protocol)
        lines = axis_views(a["n_y"], a["ry"], a["n_acs_y"], a["partial_fourier_y"])
        one = {"n_dummy": 0, "n_slices": 1, "tr": None} | extremes(a, "y")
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
            (dummies(a, tr) + lines) * sum(cycles),
            rf_layout=rf_layout(shot, scaled=True, copies=per_tr, period=tr),
            grad_layout=GradLayout.of(
                [grad_repetition(shot, "main", tr, copies=per_tr, control=UIParam.TR)]
            ),
            sequence=shot,
        )
