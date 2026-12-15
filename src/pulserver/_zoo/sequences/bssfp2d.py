"""pypulseqpp's 2D balanced SSFP bound to the scanner UI: free-running, retrospective and prospective cine.

One TR, in play order: the slice-selective excitation; the readout with its
prephasers on all three axes; the rewinders that balance every axis. Each
slice plays its own train, and the frames of a cine follow one another.
"""

import math

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.bssfp2D_sequence import (
    BALANCED_T2_S,
    PROSPECTIVE_DUMMIES,
    RETROSPECTIVE_WINDOW,
    STEADY_STATE_TOLERANCE,
    Ordering,
    bssfp2d,
    prospective_starts,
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
    set_recon_parameters,
)
from pulserver.protocol import ImagingMode, TriggerType, TRPreset, UIParam, UserKey
from pulserver.tools import (
    design_clear_of_forbidden_bands,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: Phase-encode order of an ungated cine, by the value of the ``ordering`` option:
#: every frame in k-space order, or every line of the grid in golden-ratio order,
#: for real-time frames or a binning by the recorded physiological signal in the
#: reconstruction; or interleaved, the scanner's real-time cine: the central phase
#: resolution, every ``ry``-th line a frame, the frames together sampling every
#: line.
ORDERINGS = tuple(choice.value for choice in Ordering)

#: Fraction of the phase encodes an ``interleaved`` real-time cine acquires:
#: with ``ry`` 3 at TR 2.5 ms and 160 lines, frames of about 60 ms.
REALTIME_PHASE_RESOLUTION = 0.45

#: Breathing rate a respiratory-triggered cine is timed to (breaths per
#: minute): each breath triggers one segment of every cardiac phase.
RESPIRATORY_RATE_BPM = 15.0

#: Shortest part of a breath left free for the next respiratory trigger (s).
RESPIRATORY_WINDOW = 1.5


class Bssfp2D(SequencePlugin):
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=45.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=2.0,
            range_max=20.0,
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
            default=300.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.PHASE_FOV: TypeInFloat(
            "fov_y",
            default=300.0,
            unit="mm",
            scale=1e-3,
            range_min=50.0,
            range_max=500.0,
        ),
        UIParam.NX: TypeInInt(
            "n_x", default=192, range_min=32, range_max=512, range_incr=2
        ),
        UIParam.NY: TypeInInt(
            "n_y", default=192, range_min=32, range_max=512, range_incr=2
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
            unit="mm",
            scale=1e-3,
            range_min=1.0,
            range_max=20.0,
            default=8.0,
        ),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.TRIGGER_TYPE: Dropdown(
            "trigger_type", TriggerType, default=TriggerType.NONE
        ),
        UIParam.NUM_FRAMES: TypeInInt(
            "n_phases", default=25, range_min=1, range_max=100
        ),
        UIParam.TRIGGER_DELAY: TypeInFloat(
            "trigger_delay",
            default=0.0,
            unit="ms",
            scale=1e-3,
            range_min=0.0,
            range_max=2000.0,
        ),
        UIParam.TRIGGER_WINDOW: TypeInFloat(
            "trigger_window",
            default=0.0,
            unit="ms",
            scale=1e-3,
            range_min=0.0,
            range_max=1000.0,
        ),
        UIParam.HEART_RATE: TypeInInt(
            "heart_rate_bpm", unit="bpm", range_min=30, range_max=200, default=60
        ),
        UserKey.USER12: TypeInFloat(
            "phase_resolution",
            unit="%",
            scale=1e-2,
            range_min=25.0,
            range_max=100.0,
            default=REALTIME_PHASE_RESOLUTION * 100,
            description="Phase resolution of interleaved real-time, %",
        ),
        UserKey.USER0: TypeInInt(
            "n_dummy",
            default=-1,
            range_min=-1,
            range_max=4096,
            automatic=-1,
            description="Dummy scans, -1 until steady state",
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
            default=1.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UserKey.USER39: TypeInInt(
            "ordering",
            range_min=0,
            range_max=len(ORDERINGS) - 1,
            default=0,
            reload=True,
            description="View order: 0 sequential, 1 golden, 2 interleaved",
        ),
        UserKey.USER44: TypeInInt(
            "retrospective",
            range_min=0,
            range_max=1,
            default=0,
            reload=True,
            description="Retrospective gating: 0 off, 1 on",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        designed = design_clear_of_forbidden_bands(
            bssfp2d, system, _gated(system, protocol, self.options)
        )
        args = protocol.arguments
        stated = {
            "Gating": _gating(protocol, self.options),
            "Ordering": _ordering(protocol, self.options),
            "CardiacPhases": int(args["n_phases"]),
        }
        chain = designed if isinstance(designed, list) else [designed]
        for part in chain:
            set_recon_parameters(part, **stated)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(chain[-1])
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, *chain]

    def evaluate(self, system, protocol):
        # Each slice plays its own train, one TR per repetition, the first
        # ramping the flip angle up, ungated its lines once per frame. The design of the
        # centre and edge lines of one frame plays those repetitions of one
        # slice; ``once`` is the train of one line.
        args = protocol.arguments
        calibrating, imaging = pp.make_cartesian_axis_sampling(
            args["n_y"],
            args["ry"],
            args["n_acs_y"],
            partial_fourier=args["partial_fourier_y"],
        )
        lines = len(calibrating) + len(imaging)
        if _ordering(protocol, self.options) == "golden":
            lines = len(_golden_lines(args))
        frames_lines = None
        if _ordering(protocol, self.options) == "interleaved":
            frames_lines = _interleaved_lines(args)
            lines = max(frames_lines)
        line = design_clear_of_forbidden_bands(
            bssfp2d, system, _one_line_arguments(args, protocol, self.options)
        )
        tr = line.definitions["TR"][0]
        once = line.duration()[0] - (len(_designed_lines(args)) - 1) * tr
        gating = _gating(protocol, self.options)
        n_dummy = _dummies(args, tr, gating)
        frames = args["n_phases"] if gating == "none" else 1
        played = sum(frames_lines) if frames_lines else frames * lines
        train = once + (n_dummy + played - 1) * tr
        # A frame of an ungated cine plays every line once; a gated one's
        # cardiac phase plays the lines of a segment.
        frame_time = lines * tr if args["n_phases"] > 1 else None
        if gating != "none":
            g = _segmented(args, tr, protocol, self.options)
            frame_time = g["views_per_segment"] * tr
            segments = _segments(args, g["views_per_segment"])
            rr = _period(args, protocol)
            if gating == "prospective" and g["trigger_window"] > 0.0:
                # Every heartbeat opens on its own trigger with the dummies:
                # a heartbeat a segment.
                lead = n_dummy + round(args["trigger_delay"] / tr)
                last = lead + args["n_phases"] * segments[-1]
                train = (len(segments) - 1) * rr + once + (last - 1) * tr
            elif gating == "prospective":
                # One trigger, on the first excitation, opens the slice; the trigger
                # delay and the heartbeats after the first are repetitions
                # that do not acquire.
                starts = prospective_starts(
                    segments, args["n_phases"], n_dummy, rr, tr, args["trigger_delay"]
                )
                played = starts[-1] + args["n_phases"] * segments[-1]
                train = once + (played - 1) * tr
            else:
                per_segment = math.ceil(
                    RETROSPECTIVE_WINDOW * rr / (g["views_per_segment"] * tr)
                )
                cycles = per_segment * sum(segments)
                train = once + (n_dummy + cycles - 1) * tr
        scan_time = args["n_slices"] * train

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(line)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        values = {
            UIParam.TR: tr,
            UIParam.BANDWIDTH: readout_bandwidth(line),
            UIParam.SLICE_THICKNESS: line.definitions["SliceThickness"][0],
        }
        return Evaluation(
            protocol.replace(values),
            scan_time,
            rf_layout=RfLayout.from_sequence(line, start=once - tr),
            grad_layout=GradLayout.from_sequence(line, tr),
            sequence=line,
            frame_time=frame_time,
            pixel_bandwidth=pixel_bandwidth(line),
        )


#: The app's arguments for one train of one slice: ungated and in k-space
#: order, the frames counted rather than designed.
_ONE_TRAIN = {"n_slices": 1, "n_phases": 1, "ordering": "sequential"}


def _one_line_arguments(args, protocol, options) -> dict:
    """Return the app's arguments for the ungated train of one slice at the centre and edge lines."""
    arguments_ = _ungated(protocol, options)
    arguments_["n_dummy"] = 0
    arguments_["ry"] = max(1, args["n_y"] // 2)
    arguments_["n_acs_y"] = 0
    arguments_["partial_fourier_y"] = 1.0
    arguments_.update(_ONE_TRAIN)
    return arguments_


def _designed_lines(args) -> list[int]:
    """Return the lines the evaluation designs: the centre line and the edge line of k-space, the largest phase encode."""
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        args["n_y"], max(1, args["n_y"] // 2), 0, partial_fourier=1.0
    )
    return [*calibrating, *imaging]


def _gating(protocol, options) -> str:
    """Return the ``gating`` of the app the trigger choice selects: a respiratory trigger is prospective."""
    trigger = protocol.arguments["trigger_type"]
    if trigger == TriggerType.RESPIRATORY:
        return "prospective"
    if trigger == TriggerType.ECG:
        if options["retrospective"]:
            return "retrospective"
        return "prospective"
    return "none"


def _ordering(protocol, options) -> str:
    """Return the ``ordering`` of the app: the ``ordering`` option when ungated, else ``'sequential'``."""
    if _gating(protocol, options) == "none":
        return ORDERINGS[options["ordering"]]
    return "sequential"


def _period(args, protocol) -> float:
    """Return the nominal interval between triggers (s): the heartbeat, or the breath under respiratory triggering."""
    if protocol.arguments["trigger_type"] == TriggerType.RESPIRATORY:
        return 60.0 / RESPIRATORY_RATE_BPM
    return 60.0 / args["heart_rate_bpm"]


def _window(args, protocol) -> float:
    """Return the trigger window (s): the one asked for, at least :data:`RESPIRATORY_WINDOW` under respiratory triggering."""
    if protocol.arguments["trigger_type"] == TriggerType.RESPIRATORY:
        return max(args["trigger_window"], RESPIRATORY_WINDOW)
    return args["trigger_window"]


def _golden_lines(args) -> list[int]:
    """Return the lines a golden free-running frame visits: every line of the grid partial Fourier keeps."""
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        args["n_y"], 1, 0, partial_fourier=args["partial_fourier_y"]
    )
    return [*calibrating, *imaging]


def _interleaved_lines(args) -> list[int]:
    """Return the lines each frame of an ``interleaved`` free-running series plays: every ``ry``-th of the central ``phase_resolution`` of the grid."""
    lines = sorted(_golden_lines(args))
    kept = max(args["ry"], round(args["n_y"] * args["phase_resolution"]))
    first = args["n_y"] // 2 - kept // 2
    central = [line for line in lines if first <= line < first + kept]
    return [len(central[f % args["ry"] :: args["ry"]]) for f in range(args["n_phases"])]


def _dummies(args, tr: float, gating: str) -> int:
    """Return the dummy repetitions the app plays ahead of a slice's first readout."""
    if args["n_dummy"] is not None:
        return int(args["n_dummy"])
    if gating == "prospective":
        return PROSPECTIVE_DUMMIES
    n = sequences.steady_state_dummies(
        tr,
        args["flip_angle_deg"],
        t2_s=BALANCED_T2_S,
        tolerance=STEADY_STATE_TOLERANCE,
    )
    if gating == "retrospective":
        n = min(n, max(1, round(60.0 / args["heart_rate_bpm"] / tr)))
    return n


def _ungated(protocol, options) -> dict:
    """Return the app's arguments of an ungated design of ``protocol``, in its view order."""
    arguments_ = dict(protocol.arguments)
    del arguments_["trigger_type"]
    del arguments_["trigger_window"]
    arguments_["ordering"] = _ordering(protocol, options)
    return arguments_


def _segmented(args, tr: float, protocol, options) -> dict:
    """Return the gating arguments: as many lines per segment as one cardiac phase of a heartbeat holds.

    Raises
    ------
    ValueError
        If one line per cardiac phase does not fit the heartbeat.
    """
    rr = _period(args, protocol)
    gating = _gating(protocol, options)
    window = _window(args, protocol) if gating == "prospective" else 0.0
    leading = _dummies(args, tr, gating) * tr if gating == "prospective" else 0.0
    free = rr - window - args["trigger_delay"] - leading
    views = math.floor(free / (args["n_phases"] * tr) + 1e-9)
    if views < 1:
        raise ValueError(
            f"{args['n_phases']} cardiac phases of one line do not fit the "
            f"{rr * 1e3:.0f} ms between triggers"
        )
    gated = {
        "gating": gating,
        "views_per_segment": views,
        "n_phases": args["n_phases"],
        "trigger_delay": args["trigger_delay"],
        "trigger_window": window,
        "trigger_channel": str(protocol.arguments["trigger_type"]),
    }
    if gating != "none":
        gated["heart_rate_bpm"] = 60.0 / rr
    return gated


def _segments(args, views: int) -> list[int]:
    """Return the lines of each segment of a slice."""
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        args["n_y"],
        args["ry"],
        args["n_acs_y"],
        partial_fourier=args["partial_fourier_y"],
    )
    lines = len(calibrating) + len(imaging)
    return [min(views, lines - i) for i in range(0, lines, views)]


def _gated(system, protocol, options) -> dict:
    """Return the app's arguments of ``protocol``, gated as its trigger choice selects."""
    arguments_ = _ungated(protocol, options)
    if _gating(protocol, options) == "none":
        return arguments_
    args = protocol.arguments
    line = design_clear_of_forbidden_bands(
        bssfp2d, system, _one_line_arguments(args, protocol, options)
    )
    arguments_.update(_segmented(args, line.definitions["TR"][0], protocol, options))
    return arguments_
