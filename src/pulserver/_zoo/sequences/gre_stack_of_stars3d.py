"""pypulseqpp's stack-of-stars gradient echo bound to the scanner UI, its partitions counted by the number of slices."""

from pypulseqpp.sequences.sequence.gre_stack_of_stars3D_sequence import (
    gre_stack_of_stars3d,
)

from pulserver.design import (
    ChoiceParam,
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    SequencePlugin,
    StatedParam,
    TimeParam,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    achieved,
    arguments,
    axis_views,
    dummies,
    extremes,
    grad_repetition,
    nyquist_spokes,
    repetitions_of,
    rf_layout,
    slab,
    turned,
    user_entries,
)


class GreStackOfStars3D(SequencePlugin):
    app = slab(gre_stack_of_stars3d)
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.THREE_D),
        UIParam.EXCITATION: ChoiceParam(
            "excitation", Excitation, default=Excitation.SLAB
        ),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80000, presets={TEPreset.MINIMUM: None}
        ),
        UIParam.TR: TimeParam(
            "tr", range_min=2000, range_max=5_000_000, presets={TRPreset.MINIMUM: None}
        ),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=1e3, range_max=1e6
        ),
        UIParam.FOV: FloatParam(
            "fov", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n", range_min=32, range_max=512, range_incr=2),
        UIParam.NSLICES: IntParam("n_z", range_min=4, range_max=256),
        UIParam.SLICE_THICKNESS: FloatParam(
            "slice_thickness",
            unit="mm",
            scale=1e-3,
            range_min=0.1,
            range_max=20.0,
            range_incr=0.1,
        ),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.RZ: IntParam("rz", range_min=1, range_max=4),
    }

    protocol |= user_entries(app, protocol)

    def evaluate(self, system, protocol):
        # A TR plays one spoke. Spokes in a few directions at the centre and edge
        # partitions are designed: the TR, the values it achieves and the largest
        # encodes the scan plays. The scan time counts the spokes of every acquired
        # partition.
        a = arguments(self, protocol)
        nyquist = nyquist_spokes(a["n"])
        spokes = len(range(0, nyquist, a["ry"]))
        partitions = axis_views(a["n_z"], a["rz"], a["n_acs_z"], a["partial_fourier_z"])
        one = {"n_dummy": 0} | extremes(a, "z") | {"ry": turned(nyquist)}
        main = self.app(system, **(protocol.arguments | one))
        _, tr = repetitions_of(main)
        values = achieved(self, main)
        return Evaluation(
            protocol.replace(values),
            (dummies(a, tr) + spokes * partitions) * tr,
            rf_layout=rf_layout(main, scaled=True),
            grad_layout=GradLayout.of(
                [grad_repetition(main, "main", values[UIParam.TR], control=UIParam.TR)]
            ),
            sequence=main,
        )
