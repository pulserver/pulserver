"""pypulseqpp's 2D gradient echo bound to the scanner UI."""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

from pulserver.design import (
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    SequencePlugin,
    StatedParam,
    TimeParam,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved,
    arguments,
    axis_views,
    band_entries,
    dummies,
    explicit_bands,
    extremes,
    grad_repetition,
    packets,
    rf_layout,
    user_entries,
)

#: Explicit saturation bands the console may place, each played while it is
#: placed; 0 offers none.
BANDS = 6


class Gre2D(SequencePlugin):
    app = explicit_bands(gre2d, BANDS) if BANDS else gre2d
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.TWO_D),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: TimeParam(
            "te",
            range_min=1000,
            range_max=80000,
            range_incr=10,
            options=(5000, 8000),
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=1000,
            range_max=5_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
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

    if BANDS:
        protocol |= band_entries(BANDS)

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
            rf_layout=rf_layout(
                shot, scaled=True, copies=per_tr, period=tr, banded=bool(BANDS)
            ),
            grad_layout=GradLayout.of(
                [grad_repetition(shot, "main", tr, copies=per_tr, control=UIParam.TR)]
            ),
            sequence=shot,
        )
