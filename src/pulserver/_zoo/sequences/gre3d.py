"""pypulseqpp's 3D gradient echo bound to the scanner UI, its partitions counted by the number of slices."""

import functools

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d

from pulserver.design import (
    ChoiceParam,
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    SequencePlugin,
    StatedParam,
    TimeParam,
    option,
)
from pulserver.protocol import Excitation, ImagingMode, TEPreset, TRPreset, UIParam
from pulserver.tools import (
    OPTIONS,
    achieved,
    arguments,
    dummies,
    extremes,
    grad_repetition,
    repetitions_of,
    rf_layout,
    slab,
    user_entries,
    wave_entries,
    waved,
)

#: Wave-CAIPI: sinusoidal gradients on the phase- and partition-encoding axes
#: during each readout, the calibration region acquired first without them;
#: adds their amplitude and cycles as user entries.
WAVE = option("wave", False, **OPTIONS["wave"])

#: Sample only the phase encodes inside the ky-kz ellipse.
ELLIPTICAL = option("elliptical", True, **OPTIONS["elliptical"])


class Gre3D(SequencePlugin):
    app = slab(gre3d)
    app = functools.partial(app, elliptical_sampling=ELLIPTICAL)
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
            "fov_x", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.PHASE_FOV: FloatParam(
            "fov_y", unit="mm", scale=1e-3, range_min=50.0, range_max=500.0
        ),
        UIParam.NX: IntParam("n_x", range_min=32, range_max=512, range_incr=2),
        UIParam.NY: IntParam("n_y", range_min=32, range_max=512, range_incr=2),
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

    if WAVE:
        protocol |= wave_entries()

    protocol |= user_entries(app, protocol)

    def evaluate(self, system, protocol):
        # A TR plays one view. The centre and edge views of both phase-encoding axes are
        # designed: the TR, the values it achieves and the largest encodes the scan
        # plays. The scan time counts the views, the wave-free calibration views among
        # them under the wave.
        a = arguments(self, protocol)
        calibrating, imaging = pp.count_cartesian_plane_sampling(
            (a["n_y"], a["n_z"]),
            (a["ry"], a["rz"]),
            (a["n_acs_y"], a["n_acs_z"]),
            caipi_shift=a["caipi_shift"],
            partial_fourier=(a["partial_fourier_y"], a["partial_fourier_z"]),
            elliptical=a["elliptical_sampling"],
            elliptical_acs=a["elliptical_acs"],
            sampling=a.get("sampling", "lattice"),
        )
        views = (calibrating if waved(a) else 0) + calibrating + imaging
        one = {"n_dummy": 0} | extremes(a, "y", "z")
        main = self.app(system, **(protocol.arguments | one))
        _, tr = repetitions_of(main)
        values = achieved(self, main)
        return Evaluation(
            protocol.replace(values),
            (dummies(a, tr) + views) * tr,
            rf_layout=rf_layout(main, scaled=True),
            grad_layout=GradLayout.of(
                [grad_repetition(main, "main", values[UIParam.TR], control=UIParam.TR)]
            ),
            sequence=main,
        )
