"""pypulseqpp's 2D gradient-echo EPI bound to the scanner UI.

One shot, in play order: the fat saturation pulse; its spoiler; the
slice-selective excitation; the read, phase and slice prephasers; the echo
train, each line a read lobe with the phase blip; the rewinders; the wait to
the next shot. The shots of a slice group fill one TR.
"""

import dataclasses
import math
from typing import Any

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.epi2D_sequence import (
    NAVIGATOR_LINES,
    Calibration,
    epi2d,
)

from pulserver.design import (
    Checkbox,
    DesignPeriod,
    DropdownFloat,
    Evaluation,
    GradLayout,
    GradRepetition,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
    design_period,
)
from pulserver.protocol import ImagingMode, TEPreset, TRPreset, UIParam, UserKey
from pulserver.tools import (
    dummy_count,
    imaging_readout,
    pixel_bandwidth,
    readout_bandwidth,
)

#: The calibration every scan opens with, by the value of the ``calibration``
#: option: ``"fleet"``, the default, segmented EPI with the imaging train's echo
#: spacing, its shots of a slice in rapid succession, in each phase-encode
#: polarity, so the coil sensitivities are distorted as the images are; or
#: ``"gre"``, a gradient echo per line, undistorted.
CALIBRATIONS = tuple(choice.value for choice in Calibration)

#: CHESS passband (ppm). Wider than the fat peak so that fat moved by the
#: head's field at 7 T is still saturated, while water on resonance is spared.
FAT_SATURATION_BANDWIDTH_PPM = 3.0


#: The EPI field pair: it repeats at a period of its own, ``field_pair``,
#: which a scanner lengthens where the pair is over a limit
#: (:class:`~pulserver.design.DesignPeriod`), so no layout of the TR states it.
_FIELD_PAIR = ("field_forward", "field_reversed")


class Epi2D(SequencePlugin):
    # Twofold readout oversampling keeps the ramp-sampled flat top within the
    # spacing of the readout field of view, so it can be resampled onto a grid.
    protocol = {
        UIParam.IMAGING_MODE: ImagingMode.TWO_D,
        # On by default: with the fat shifted many pixels along the phase
        # encode, an EPI without it shows the scalp over the brain.
        UIParam.FAT_SAT: Checkbox("fat_saturation", default=True),
        UIParam.FLIP: TypeInFloat(
            "flip_angle_deg", default=70.0, unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: DropdownFloat(
            "te",
            unit="ms",
            scale=1e-3,
            range_min=1.0,
            range_max=200.0,
            presets={TEPreset.MINIMUM: None},
            default=TEPreset.MINIMUM,
        ),
        UIParam.TR: DropdownFloat(
            "tr",
            default=TRPreset.MINIMUM,
            unit="ms",
            scale=1e-3,
            range_min=10.0,
            range_max=10000.0,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: TypeInFloat(
            "readout_bandwidth_hz",
            default=500000.0,
            unit="Hz",
            range_min=1e3,
            range_max=2e6,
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
        UIParam.NUM_FRAMES: TypeInInt(
            "n_frames", default=1, range_min=1, range_max=1000
        ),
        UIParam.NUM_SHOTS: TypeInInt("n_shots", default=1, range_min=1, range_max=16),
        UIParam.RY: TypeInInt("ry", default=1, range_min=1, range_max=4),
        UIParam.MULTIBAND: TypeInInt("multiband", default=1, range_min=1, range_max=8),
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
            default=2.0,
            range_min=1.0,
            range_max=4.0,
            range_incr=0.1,
            description="Readout oversampling",
        ),
        UserKey.USER35: TypeInInt(
            "volume_output",
            range_min=0,
            range_max=1,
            default=0,
            description="TTL output per volume: 0 off, 1 on",
        ),
        UserKey.USER12: TypeInInt(
            "calibration",
            range_min=0,
            range_max=len(CALIBRATIONS) - 1,
            default=CALIBRATIONS.index("fleet"),
            reload=True,
            description="Calibration: 0 fleet, 1 gre",
        ),
        # The odd/even phase correction: off, a blip-free reference train in a
        # dummy shot of each slice, which the reconstruction fits echo by echo;
        # on, navigator lines at the start of every shot instead, which
        # lengthen the minimum TE.
        UserKey.USER36: TypeInInt(
            "navigator",
            range_min=0,
            range_max=1,
            default=0,
            reload=True,
            description="Navigator: 0 off, 1 on",
        ),
        UIParam.NEX: TypeInInt(range_min=1, range_max=16),
    }

    def generate(self, system, protocol):
        args = protocol.arguments
        args["calibration"] = CALIBRATIONS[self.options["calibration"]]
        if self.options["navigator"]:
            args["phase_reference"] = False
            args["navigator_lines"] = NAVIGATOR_LINES
        else:
            args["phase_reference"] = True
            args["navigator_lines"] = 0
        args["fat_saturation_bandwidth_ppm"] = FAT_SATURATION_BANDWIDTH_PPM
        args = _stretched_pair(system, args)
        designed = epi2d(system, **args)
        # Noise prescan: readouts with the RF off at the dwell of the main
        # readout, which the reconstruction whitens the channels with.
        n_samples, dwell = imaging_readout(designed[-1])
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        return [noise, *designed]

    def evaluate(self, system, protocol):
        # One design of one slice group, one frame and no dummies holds a shot
        # of every sequence of the chain; the scan's are counted from it by
        # the function's own rules. A cycle plays one shot of every slice
        # group of a packet, and a TR the shots of a volume. The RF layout is
        # the TR alone; a scanner costs each prescan over its own TR. The
        # gradient layout costs a shot of that group over the TR, and a
        # calibration shot of it, at its shortest, over the period the scan's
        # calibration plays.
        args = protocol.arguments
        args["calibration"] = CALIBRATIONS[self.options["calibration"]]
        if self.options["navigator"]:
            args["phase_reference"] = False
            args["navigator_lines"] = NAVIGATOR_LINES
        else:
            args["phase_reference"] = True
            args["navigator_lines"] = 0
        args["fat_saturation_bandwidth_ppm"] = FAT_SATURATION_BANDWIDTH_PPM
        args = _stretched_pair(system, args)
        multiband = args["multiband"]
        if args["n_slices"] % multiband:
            raise ValueError(
                f"the slice count {args['n_slices']} is not a multiple of the "
                f"multiband factor {multiband}"
            )
        groups = args["n_slices"] // multiband
        # The bands of a group lie `groups` slices apart, which the one group
        # designed alone keeps by spacing its slices that far apart.
        step = groups * (args["slice_thickness"] + args["slice_spacing"])
        one = {
            "n_slices": multiband,
            "slice_spacing": step - args["slice_thickness"],
            "tr": None,
            "n_frames": 1,
            "n_dummy": 0,
            # The reference only fills a dummy shot, which `played` counts.
            "phase_reference": False,
        }
        n_shots, n_frames = args["n_shots"], args["n_frames"]
        raster = system.block_duration_raster
        # The field pair is designed at its shortest TR, so its one group
        # times a shot; the TR it plays is counted from `args`.
        shot_args = dict(args)
        shot_args.update(one)
        shot_args["field_pair_tr"] = None
        *prescans, volume = epi2d(system, **shot_args)
        stem = volume.definitions["Name"]
        named = {seq.definitions["Name"]: seq for seq in prescans}
        references = 1 if f"{stem}_reference" in named else 0
        volumes = references + n_frames
        shot = volume.definitions["TR"][0] / n_shots
        group_args = dict(args)
        group_args["n_slices"] = groups
        sizes, cycles = _cycles(group_args, shot, raster)
        # The time series, and the reference volume that follows a
        # calibration without FLEET's two polarities, each play their dummy
        # cycles first, packet by packet.
        n_dummy = args["n_dummy"]
        if n_dummy is None:
            # As the function plays them: a slice is excited once a cycle.
            excitations = dummy_count(args, max(cycles))
            n_dummy = math.ceil(excitations / n_shots) if n_frames > 1 else excitations
        dummy_cycles = n_dummy * (n_shots if n_frames > 1 else 1)
        if not self.options["navigator"]:
            # The reference plays in the last dummy cycle, so there is one.
            dummy_cycles = max(dummy_cycles, 1)
        played = (volumes - n_frames + 1) * dummy_cycles + volumes * n_shots
        tr = n_shots * max(cycles)
        # The calibration plays every slice single-band, each slice alike, at
        # its own shortest TR; the field pair and the SBRef each image the
        # stack once.
        calibration = named.get(f"{stem}_calibration")
        stacks = _stack_prescans(args, named, stem, raster)
        # The fat saturation is numbered after the excitation, so the
        # excitation keeps the number the listing, made with it on, gives it.
        layout = RfLayout.from_sequence(
            volume, copies=max(sizes), period=tr, banded=True
        )
        values = {
            UIParam.TE: volume.definitions["TE"][0],
            UIParam.TR: tr,
            UIParam.BANDWIDTH: readout_bandwidth(volume),
            UIParam.SLICE_THICKNESS: volume.definitions["SliceThickness"][0],
        }
        # A TR plays a cycle per shot of a slice, each the shots of a packet
        # and the wait that closes it.
        per_shot, left = divmod(_repetitions(volume), n_shots)
        main_shot = None
        if not left:
            main_shot = GradRepetition.from_sequence(
                volume,
                "main",
                tr,
                copies=max(sizes) * per_shot,
                groups=n_shots,
            )
        shots = [main_shot]
        shots += _prescan_repetitions(args, calibration, stacks)

        scan_time = played * sum(cycles)
        if calibration is not None:
            scan_time += groups * calibration.duration()[0]
        for stack in stacks:
            scan_time += stack.duration

        # The noise prescan plays first.
        n_samples, dwell = imaging_readout(volume)
        noise = sequences.noise_scan(system, dwell=dwell, n_samples=n_samples)
        scan_time += noise.duration()[0]

        return Evaluation(
            protocol.replace(values),
            scan_time,
            info=_bandwidth_note(
                system, args["readout_bandwidth_hz"], *imaging_readout(volume)
            ),
            rf_layout=layout,
            grad_layout=GradLayout.from_repetitions(shots),
            sequence=volume,
            echo_spacing=volume.definitions["EchoSpacing"][0],
            pixel_bandwidth=pixel_bandwidth(volume),
            frame_time=tr if n_frames > 1 else None,
            periods=_pair_period(prescans, stacks),
        )


def _pair_period(prescans, stacks):
    """Return the field pair's :class:`~pulserver.design.DesignPeriod`, none where the chain plays no pair."""
    pair = [stack for stack in stacks if stack.name in _FIELD_PAIR]
    if not pair:
        return ()
    stem = pair[0].shot.definitions["Name"].rsplit("_", 2)[0]
    names = [str(seq.definitions["Name"]) for seq in prescans]
    # File 0 of the generated chain is the noise prescan.
    files = tuple(1 + names.index(f"{stem}_{stack.name}") for stack in pair)
    return (DesignPeriod("field_pair", files, pair[0].own),)


@dataclasses.dataclass(frozen=True)
class _Stack:
    """A prescan of the chain that images the whole stack once.

    ``shot`` is the prescan of one slice group, without dummies, whose shots
    every shot of the prescan plays alike; ``sizes`` and ``cycles`` are the
    packets of the prescan and the duration (s) of one cycle of each;
    ``duration`` (s) and ``tr`` (s) are the prescan's as it plays,
    ``own`` (s) its TR before a scanner lengthened it.
    """

    name: str
    shot: pp.Sequence
    sizes: list[int]
    cycles: list[float]
    duration: float
    tr: float
    own: float


def _stack_prescans(args, named, stem, raster, own_pair_tr=None):
    """Return the field pair, forward then reversed, and the SBRef of the chain, as the function plays them.

    Each is counted from its one-group design in ``named`` (``n_dummy = 0``)
    by the function's rules: one frame, its dummy cycles packet by packet
    first, at least one with a phase reference, every slice single-band; the
    field pair with ``n_shots * ry`` shots at its own shortest TR, the SBRef
    with the scan's shots at the scan's TR. ``own_pair_tr`` (s) is the field
    pair's TR as prescribed, before a scanner lengthened it; ``None`` its
    shortest.
    """
    multiband, n_shots = args["multiband"], args["n_shots"]
    stated = []
    for name, slices, shots, tr in (
        (
            "field_forward",
            args["n_slices"],
            n_shots * args["ry"],
            args.get("field_pair_tr"),
        ),
        (
            "field_reversed",
            args["n_slices"],
            n_shots * args["ry"],
            args.get("field_pair_tr"),
        ),
        ("sbref", args["n_slices"], n_shots, args["tr"]),
    ):
        one = named.get(f"{stem}_{name}")
        if one is None:
            continue
        # The one group is `multiband` slices, each played single-band.
        designed = multiband
        shot = one.definitions["TR"][0] / (shots * designed)
        sizes, cycles = _cycles(
            {"n_slices": slices, "n_shots": shots, "tr": tr, "n_frames": 1},
            shot,
            raster,
        )
        # One frame: a slice is excited once a cycle, and the reference
        # plays in the last dummy cycle. A spin-echo pair settles at 90 degrees.
        spin_echo = float(one.definitions.get("FieldPairSpinEcho", [0.0])[0]) > 0
        settling = args
        if spin_echo:
            settling = dict(args)
            settling["flip_angle_deg"] = 90.0
        dummy_cycles = dummy_count(settling, max(cycles) if tr is None else tr / shots)
        if args["phase_reference"]:
            dummy_cycles = max(dummy_cycles, 1)
        played = dummy_cycles + shots
        stack_tr = shots * max(cycles) if tr is None else tr
        own = own_pair_tr if name in _FIELD_PAIR else tr
        stated.append(
            _Stack(
                name,
                one,
                sizes,
                cycles,
                played * sum(cycles),
                stack_tr,
                _own_period(slices, shots, shot, raster, tr, own, cycles),
            )
        )
    return stated


def _own_period(slices, shots, shot, raster, tr, own, cycles):
    """Return the TR (s) a stack prescan plays at ``own`` (``None`` its shortest), ``cycles`` being its cycles at ``tr``."""
    if own is not None:
        return own
    if tr is not None:
        cycles = _cycles(
            {"n_slices": slices, "n_shots": shots, "tr": None, "n_frames": 1},
            shot,
            raster,
        )[1]
    return shots * max(cycles)


def _prescan_repetitions(args, calibration, stacks):
    """Return the gradient repetitions of the calibration and the field pair.

    Each is the heaviest shot of the prescan the group designed at its
    shortest, where each of its shots is one repetition: a shot unsampled in
    part is not, and is left to the check of the stored design. The
    calibration repeats every shot, every slice alike; the field pair plays,
    as the scan does, a cycle per shot of a slice, each the shots of a packet
    and its wait, single-band, over its own TR.
    """
    stated = []
    if calibration is not None:
        shots = _excitations(calibration)
        if _repetitions(calibration) == shots:
            period = calibration.duration()[0] / shots
            stated.append(
                GradRepetition.from_sequence(calibration, "calibration", period)
            )
    for stack in stacks:
        if stack.name != "field_forward":
            continue
        short = stack.shot
        if _repetitions(short) != _excitations(short):
            continue
        stated.append(
            GradRepetition.from_sequence(
                short,
                "field_pair",
                args["n_shots"] * max(stack.cycles),
                copies=max(stack.sizes),
                groups=args["n_shots"],
            )
        )
    return stated


def _cycles(
    args: dict[str, Any], shot: float, raster: float
) -> tuple[list[int], list[float]]:
    """Return the slices of each packet, and the duration of one cycle of each.

    A cycle plays one shot of every slice of a packet, each ``shot`` long, and
    a TR ``n_shots`` cycles.

    Raises
    ------
    ValueError
        If the TR cannot hold the shots of one slice, or the slices of a
        volume when there is more than one frame.
    """
    n_slices, n_shots, tr = args["n_slices"], args["n_shots"], args["tr"]
    cycle = None if tr is None else tr / n_shots
    per_packet = n_slices if cycle is None else max(1, int(cycle / shot + 1e-9))
    sizes = []
    for packet in pp.make_slice_packets(n_slices, per_packet):
        sizes.append(len(packet))
    packet_tr = max(sizes) * shot if cycle is None else cycle
    cycles = []
    for size in sizes:
        wait = pp.round_to_raster(packet_tr - size * shot, raster)
        cycles.append(pp.round_to_raster(size * shot + wait, raster))
    if args["n_frames"] > 1 and len(sizes) > 1:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms cannot hold the {n_slices} "
            f"excitations of a volume, {shot * 1e3:.3f} ms each per shot"
        )
    if cycle is not None and pp.round_to_raster(cycle - shot, raster) < 0:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{n_shots * shot * 1e3:.3f} ms the shots of one slice take"
        )
    return sizes, cycles


def _bandwidth_note(system, requested_hz, samples, dwell):
    """Return why an EPI line samples at ``1 / dwell`` rather than the ``requested_hz`` asked; empty where it samples at it.

    The dwell is a multiple of ``system.adc_raster_time``: the one nearest
    the request, unless the read gradient cannot sweep a ramp-sampled line in
    the time ``samples`` take at that dwell under the design's gradient
    limits, which then set it.
    """
    achieved = 1.0 / dwell
    if abs(achieved - requested_hz) <= 1e-6 * requested_hz:
        return ""
    raster = system.adc_raster_time
    nearest = max(1, round(1.0 / (requested_hz * raster))) * raster
    if dwell > nearest * (1 + 1e-9):
        why = (
            "under the design's gradient limits a ramp-sampled line needs longer "
            f"than the {1e3 * samples * nearest:.3f} ms its {samples} "
            f"samples take at {1e-3 / nearest:.0f} kHz, and the sampling interval "
            f"steps by the {1e6 * raster:g} us ADC raster"
        )
    else:
        why = (
            f"the sampling interval is a multiple of the {1e6 * raster:g} us ADC raster"
        )
    return (
        f"bandwidth {1e-3 * achieved:.0f} kHz, not {1e-3 * requested_hz:.0f} kHz: {why}"
    )


def _repetitions(sequence) -> int:
    """Return how many repetitions ``sequence`` plays."""
    return math.ceil(sequence.num_blocks / sequence.repetition()[0])


def _excitations(sequence):
    """Return the excitation pulses ``sequence`` plays."""
    instances = sequence.rf_instances()
    return sum(
        instances.definitions[number].use == "excitation"
        for number in instances.definition
    )


def _stretched_pair(system, given):
    """Return the arguments with the field pair at no shorter a TR than a scanner asked back for ``field_pair``."""
    asked = design_period(system, "field_pair")
    if asked is None:
        return dict(given)
    arguments_ = dict(given)
    arguments_["field_pair_tr"] = max(asked, given.get("field_pair_tr") or 0.0)
    return arguments_
