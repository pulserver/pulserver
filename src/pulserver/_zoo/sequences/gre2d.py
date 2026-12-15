"""pypulseqpp's 2D gradient echo bound to the scanner UI.

One shot, in play order: the placed saturation bands; the slice-selective
excitation; the slice rephaser; the read prephaser with the phase encode; the
readout; the spoiler with the phase rewinder; the wait to the next shot. The
shots of the slices in a packet fill one TR.
"""

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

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
    edge_arguments,
    pixel_bandwidth,
    saturation_band_arguments,
    saturation_band_entries,
    slice_packets,
)

#: Explicit saturation bands the console may place, each played while it is
#: placed; 0 offers none.
BANDS = 6


class Gre2D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
            "te",
            default=8.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            range_incr=0.01,
            options=(5.0, 8.0),
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=250.0,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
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
        UIParam.SLICE_THICKNESS: TypeInFloat(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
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
        UserKey.USER4: TypeInInt(
            "n_acs_y", default=24, range_min=0, range_max=128, description="ACS lines y"
        ),
        UserKey.USER6: TypeInFloat(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    if BANDS:
        protocol.update(saturation_band_entries(BANDS))

    def evaluate(self, system, protocol):
        # A shot plays one slice, and the shots of a packet fill one TR. One slice is
        # designed at the shortest TR, playing the centre line and the edge line of
        # k-space: the shot, the values it achieves and the largest encode the scan
        # plays. The scan time follows from the lines and from the packets the slices
        # are dealt into.
        args = protocol.arguments
        if BANDS:
            args = saturation_band_arguments(args, BANDS)
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_y"],
            args["ry"],
            args["n_acs_y"],
            partial_fourier=args["partial_fourier_y"],
        )
        lines = len(calibrating) + len(imaging)
        one = dict(args)
        one["n_dummy"] = 0
        one["n_slices"] = 1
        one["tr"] = None
        one.update(edge_arguments(args, "y"))
        shot = gre2d(system, **one)
        duration = shot.definitions["TR"][0]
        raster = system.block_duration_raster
        tr = args["tr"]
        if tr is not None and pp.round_to_raster(tr - duration, raster) < 0:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{duration * 1e3:.3f} ms one slice takes"
            )
        sizes, cycles = slice_packets(args["n_slices"], tr, duration, raster)
        tr, per_tr = max(cycles), max(sizes)
        values = achieved_values(self, shot)
        values[UIParam.TR] = tr
        return Evaluation(
            protocol.replace(values),
            (dummy_count(args, tr) + lines) * sum(cycles),
            rf_layout=RfLayout.from_sequence(
                shot, copies=per_tr, period=tr, banded=bool(BANDS)
            ),
            grad_layout=GradLayout.from_sequence(shot, tr, copies=per_tr),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        if BANDS:
            args = saturation_band_arguments(args, BANDS)
        return gre2d(system, **args)
