"""Scanner sequence plugin for 2D multi-echo gradient echo, implemented in pypulseqpp.

Each shot starts with slice-selective excitation, followed by the readout
prephaser, phase-encoding gradient and slice rephaser. Readouts are separated
by the readout gradient transitions to the next echo. The final echo is
followed by the spoiler, phase rewinder and delay before the next shot.
Shots for all slices in a packet occupy one TR.
"""

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.gre_multiecho2D_sequence import gre_multiecho2d

from pulserver.design import (
    Evaluation,
    Float,
    GradLayout,
    Int,
    RfLayout,
    SequencePlugin,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam, UserKey
from pulserver.tools import (
    dummy_count,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)


class GreMultiecho2D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
        UIParam.FLIP: Float(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: Float(
            "te",
            default=TEPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=80.0,
            presets={TEPreset.MINIMUM: None},
        ),
        UIParam.TR: Float(
            "tr",
            default=250.0,
            unit="ms",
            scale=1e-3,
            range_min=5.0,
            range_max=5000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.NUM_ECHOES: Int("n_echoes", default=4, range_min=1, range_max=16),
        UIParam.BANDWIDTH: Float(
            "readout_bandwidth_hz",
            default=250000.0,
            unit="Hz",
            range_min=1e3,
            range_max=1e6,
        ),
        UIParam.FOV: Float(
            "fov_x",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: Float(
            "fov_y",
            default=220.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: Int("n_x", default=128, range_min=32, range_max=512, range_incr=2),
        UIParam.NY: Int("n_y", default=128, range_min=32, range_max=512, range_incr=2),
        UIParam.NSLICES: Int("n_slices", default=1, range_min=1, range_max=64),
        UIParam.SLICE_SPACING: Float(
            "slice_spacing",
            default=0.0,
            unit="mm",
            scale=1e-3,
            range_min=0.0,
            range_max=100.0,
            range_incr=0.1,
        ),
        UIParam.SLICE_THICKNESS: Float(
            "slice_thickness",
            default=5.0,
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
        ),
        UIParam.RY: Int("ry", default=1, range_min=1, range_max=4),
        UserKey.USER0: Int(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
        ),
        UserKey.USER1: Float(
            "partial_fourier_x",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial echo",
        ),
        UserKey.USER2: Float(
            "partial_fourier_y",
            default=1.0,
            range_min=0.75,
            range_max=1.0,
            range_incr=0.01,
            description="Partial Fourier y",
        ),
        UserKey.USER4: Int(
            "n_acs_y", default=24, range_min=0, range_max=128, description="ACS lines y"
        ),
        UserKey.USER6: Float(
            "readout_oversampling",
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UserKey.USER7: Float(
            "echo_spacing",
            default=0.0,
            unit="ms",
            scale=0.001,
            range_max=100.0,
            range_incr=0.01,
            description="Echo spacing, 0 the shortest",
        ),
        # Monopolar echo train, each echo rewound; bipolar, with even echoes
        # read backwards, otherwise.
        UserKey.USER41: Int(
            "flyback",
            range_min=0,
            range_max=1,
            default=1,
            reload=True,
            description="Flyback: 0 off, 1 on",
        ),
        UIParam.NEX: Int(range_min=1, range_max=16),
    }

    def evaluate(self, system, protocol):
        args = protocol.arguments
        args["flyback"] = bool(self.options["flyback"])
        if args["echo_spacing"] == 0:
            args["echo_spacing"] = None

        # Worst case: one slice at its shortest TR, playing the centre line and the edge line of
        # k-space (the largest phase encode), without dummy scans, calibration lines or
        # partial Fourier.
        one = dict(args)
        one["n_slices"] = 1
        one["n_dummy"] = 0
        one["tr"] = None
        one["ry"] = max(1, args["n_y"] // 2)
        one["n_acs_y"] = 0
        one["partial_fourier_y"] = 1.0
        shot = gre_multiecho2d(system, **one)
        slice_time = shot.definitions["TR"][0]

        # The slices one TR cannot hold are dealt into packets; every packet
        # plays all its lines, each over one TR.
        tr = args["tr"]
        if tr is None:
            per_packet = args["n_slices"]
        elif pp.round_to_raster(tr - slice_time, system.block_duration_raster) < 0:
            raise ValueError(
                f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
                f"{slice_time * 1e3:.3f} ms one slice takes"
            )
        else:
            per_packet = max(1, int(tr / slice_time + 1e-9))
        packets = pp.make_slice_packets(args["n_slices"], per_packet)
        per_tr = max(len(packet) for packet in packets)
        if tr is None:
            tr = per_tr * slice_time
        tr = pp.round_to_raster(tr, system.block_duration_raster)

        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_y"],
            args["ry"],
            args["n_acs_y"],
            partial_fourier=args["partial_fourier_y"],
        )
        lines = len(calibrating) + len(imaging)
        scan_time = len(packets) * (dummy_count(args, tr) + lines) * tr

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(shot)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TE: shot.definitions["TE"][0],
            UIParam.TR: tr,
            UIParam.BANDWIDTH: readout_bandwidth(shot),
            UIParam.SLICE_THICKNESS: shot.definitions["SliceThickness"][0],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(shot, copies=per_tr, period=tr),
            grad_layout=GradLayout.from_sequence(shot, tr, copies=per_tr),
            sequence=shot,
            pixel_bandwidth=pixel_bandwidth(shot),
        )

    def generate(self, system, protocol):
        args = protocol.arguments
        args["flyback"] = bool(self.options["flyback"])
        if args["echo_spacing"] == 0:
            args["echo_spacing"] = None
        main = gre_multiecho2d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(main)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, main]
