"""pypulseqpp's 2D gradient-echo EPI bound to the scanner UI."""

import dataclasses
import functools
from typing import Any

import pypulseqpp as pp
from pypulseqpp.sequences.sequence.epi2D_sequence import (
    CALIBRATIONS,
    NAVIGATOR_LINES,
    epi2d,
    packet_span,
    prepared_packets,
)

from pulserver._zoo._evaluation import (
    FIELD_PAIR,
    achieved,
    arguments,
    bandwidth_note,
    count_excitations,
    dummies,
    first_readout,
    grad_repetition,
    packets,
    pixel_bandwidth,
    rf_layout,
    stretched_pair,
)
from pulserver._zoo._user import OPTIONS, OWN, user_entries
from pulserver.design import (
    BoolParam,
    DesignPeriod,
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    RfLayout,
    SequencePlugin,
    StatedParam,
    TimeParam,
    option,
)
from pulserver.protocol import (
    ImagingMode,
    TEPreset,
    TRPreset,
    UIParam,
)

#: The calibration every scan opens with: ``"fleet"``, the
#: default, segmented EPI with the imaging train's echo spacing, its shots of
#: a slice in rapid succession, in each phase-encode polarity, so the coil
#: sensitivities are distorted as the images are; or ``"gre"``, a gradient
#: echo per line, undistorted. This plugin's own, at its first own user entry.
CALIBRATION = option(
    "calibration", "fleet", choices=CALIBRATIONS, user=OWN, label="Calibration"
)
#: The odd/even phase correction: off, the default, a blip-free reference
#: train in a dummy shot of each slice, the imaging train's own with every
#: phase encode at zero, which the reconstruction fits echo by echo; on,
#: ``NAVIGATOR_LINES`` navigator lines at the start of every shot instead,
#: which lengthen the minimum TE.
NAVIGATOR = option("navigator", False, **OPTIONS["navigator"])

#: Consecutive shots of a packet sharing one fat inversion. Whole-brain
#: coverage at a standard fMRI TR needs the inversion and its null wait spread
#: over several shots; past six the TR barely shortens while each later shot
#: sits further from the fat null.
FAT_INVERSION_SHOTS = 6


class Epi2D(SequencePlugin):
    # Twofold readout oversampling keeps the ramp-sampled flat top within the
    # spacing of the readout field of view, so it can be resampled onto a grid.
    app = functools.partial(
        epi2d,
        readout_oversampling=2.0,
        calibration=CALIBRATION,
        phase_reference=not NAVIGATOR,
        navigator_lines=NAVIGATOR_LINES if NAVIGATOR else 0,
        fat_inversion_shots=FAT_INVERSION_SHOTS,
    )
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.TWO_D),
        # On by default: with the fat shifted many pixels along the phase
        # encode, an EPI without it shows the scalp over the brain. Shared
        # SPAIR, an adiabatic inversion, keeps fat nulled where B1+ falls
        # and where the head's field moves fat out of a saturation band.
        UIParam.FAT_SAT: BoolParam("fat_inversion", default=True),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1.0, range_max=90.0
        ),
        UIParam.TE: TimeParam(
            "te",
            range_min=1000,
            range_max=200000,
            presets={TEPreset.MINIMUM: None},
            default=TEPreset.MINIMUM,
        ),
        UIParam.TR: TimeParam(
            "tr",
            range_min=10000,
            range_max=10_000_000,
            presets={TRPreset.MINIMUM: None},
        ),
        UIParam.BANDWIDTH: FloatParam(
            "readout_bandwidth_hz", unit="Hz", range_min=1e3, range_max=2e6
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
        UIParam.NUM_FRAMES: IntParam("n_frames", range_min=1, range_max=1000),
        UIParam.NUM_SHOTS: IntParam("n_shots", range_min=1, range_max=16),
        UIParam.RY: IntParam("ry", range_min=1, range_max=4),
        UIParam.MULTIBAND: IntParam("multiband", range_min=1, range_max=8),
    }

    protocol |= user_entries(app, protocol)

    def generate(self, system, protocol):
        return self.app(system, **stretched_pair(system, protocol.arguments))

    def evaluate(self, system, protocol):
        # One design of one slice group, one frame and no dummies holds a shot
        # of every sequence of the chain; the scan's are counted from it by
        # the function's own rules. A cycle plays one shot of every slice
        # group of a packet, and a TR the shots of a volume. The RF layout is
        # the TR alone; a scanner costs each prescan over its own TR. The
        # gradient layout costs a shot of that group over the TR, and a
        # calibration shot of it, at its shortest, over the period the scan's
        # calibration plays.
        own = arguments(self, protocol)
        a = stretched_pair(system, own)
        multiband = a["multiband"]
        if a["n_slices"] % multiband:
            raise ValueError(
                f"the slice count {a['n_slices']} is not a multiple of the "
                f"multiband factor {multiband}"
            )
        groups = a["n_slices"] // multiband
        # The bands of a group lie `groups` slices apart, which the one group
        # designed alone keeps by spacing its slices that far apart.
        step = groups * (a["slice_thickness"] + a["slice_spacing"])
        one = {
            "n_slices": multiband,
            "slice_spacing": step - a["slice_thickness"],
            "tr": None,
            "n_frames": 1,
            "n_dummy": 0,
            # The reference only fills a dummy shot, which `played` counts.
            "phase_reference": False,
        }
        n_shots, n_frames = a["n_shots"], a["n_frames"]
        raster = system.block_duration_raster
        # The field pair is designed at its shortest TR, so its one group
        # times a shot; the TR it plays is counted from `a`.
        *prescans, volume = self.app(
            system, **(protocol.arguments | one | {"field_pair_tr": None})
        )
        stem = volume.definitions["Name"]
        named = {seq.definitions["Name"]: seq for seq in prescans}
        references = 1 if f"{stem}_reference" in named else 0
        volumes = references + n_frames
        shot = volume.definitions["TR"][0] / n_shots
        sizes, cycles = _cycles(
            a | {"n_slices": groups}, shot, raster, _inversion(volume)
        )
        # The time series, and the reference volume that follows a
        # calibration without FLEET's two polarities, each play their dummy
        # cycles first, packet by packet.
        n_dummy = a["n_dummy"]
        if n_dummy is None:
            # As the function plays them: a slice is excited once a cycle.
            excitations = dummies(a, max(cycles))
            n_dummy = -(-excitations // n_shots) if n_frames > 1 else excitations
        dummy_cycles = n_dummy * (n_shots if n_frames > 1 else 1)
        if not NAVIGATOR:
            # The reference plays in the last dummy cycle, so there is one.
            dummy_cycles = max(dummy_cycles, 1)
        played = (volumes - n_frames + 1) * dummy_cycles + volumes * n_shots
        tr = n_shots * max(cycles)
        # The calibration plays every slice single-band, each slice alike, at
        # its own shortest TR; the field pair and the SBRef each image the
        # stack once.
        calibration = named.get(f"{stem}_calibration")
        stacks = _stack_prescans(a, named, stem, raster, own.get("field_pair_tr"))
        # The fat saturation is numbered after the excitation, so the
        # excitation keeps the number the listing, made with it on, gives it.
        inversion = _inversion(volume)
        if inversion is None:
            layout = rf_layout(
                volume, scaled=True, copies=max(sizes), period=tr, banded=True
            )
        else:
            layout = _shared_inversions(
                rf_layout(volume, scaled=True, period=tr, banded=True),
                n_shots,
                max(sizes),
                int(inversion[2]),
            )
        values = achieved(self, volume) | {UIParam.TR: tr}
        # A TR plays a cycle per shot of a slice, each the shots of a packet
        # and the wait that closes it.
        per_shot, left = divmod(
            -(-volume.num_blocks // volume.repetition()[0]), n_shots
        )
        shots = [
            None
            if left
            else grad_repetition(
                volume,
                "main",
                tr,
                copies=max(sizes) * per_shot,
                groups=n_shots,
                control=UIParam.TR,
            )
        ]
        shots += _prescan_repetitions(a, calibration, stacks)
        return Evaluation(
            protocol.replace(values),
            played * sum(cycles)
            + (0.0 if calibration is None else groups * calibration.duration()[0])
            + sum(stack.duration for stack in stacks),
            info=bandwidth_note(
                system, a["readout_bandwidth_hz"], *first_readout(volume)
            ),
            rf_layout=layout,
            grad_layout=GradLayout.of(shots),
            sequence=volume,
            echo_spacing=volume.definitions["EchoSpacing"][0],
            pixel_bandwidth=pixel_bandwidth(*first_readout(volume)),
            frame_time=tr if n_frames > 1 else None,
            periods=_pair_period(prescans, stacks),
        )


def _pair_period(prescans, stacks):
    """Return the field pair's :class:`~pulserver.design.DesignPeriod`, none where the chain plays no pair."""
    pair = [stack for stack in stacks if stack.name in FIELD_PAIR]
    if not pair:
        return ()
    stem = pair[0].shot.definitions["Name"].rsplit("_", 2)[0]
    names = [str(seq.definitions["Name"]) for seq in prescans]
    files = tuple(names.index(f"{stem}_{stack.name}") for stack in pair)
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


def _stack_prescans(a, named, stem, raster, own_pair_tr=None):
    """Return the field pair, forward then reversed, and the SBRef of the chain, as the function plays them.

    Each is counted from its one-group design in ``named`` (``n_dummy = 0``)
    by the function's rules: one frame, its dummy cycles packet by packet
    first, at least one with a phase reference, every slice single-band; the
    field pair with ``n_shots * ry`` shots at its own shortest TR, the SBRef
    with the scan's shots at the scan's TR. ``own_pair_tr`` (s) is the field
    pair's TR as prescribed, before a scanner lengthened it; ``None`` its
    shortest.
    """
    multiband, n_shots = a["multiband"], a["n_shots"]
    stated = []
    for name, slices, shots, tr in (
        ("field_forward", a["n_slices"], n_shots * a["ry"], a.get("field_pair_tr")),
        ("field_reversed", a["n_slices"], n_shots * a["ry"], a.get("field_pair_tr")),
        ("sbref", a["n_slices"], n_shots, a["tr"]),
    ):
        one = named.get(f"{stem}_{name}")
        if one is None:
            continue
        # The one group is `multiband` slices, each played single-band.
        designed = multiband
        shot = one.definitions["TR"][0] / (shots * designed)
        inversion = _inversion(one)
        sizes, cycles = _cycles(
            {"n_slices": slices, "n_shots": shots, "tr": tr, "n_frames": 1},
            shot,
            raster,
            inversion,
        )
        # One frame: a slice is excited once a cycle, and the reference
        # plays in the last dummy cycle. A spin-echo pair settles at 90 degrees.
        spin_echo = float(one.definitions.get("FieldPairSpinEcho", [0.0])[0]) > 0
        settling = a | {"flip_angle_deg": 90.0} if spin_echo else a
        dummy_cycles = dummies(settling, max(cycles) if tr is None else tr / shots)
        if a["phase_reference"]:
            dummy_cycles = max(dummy_cycles, 1)
        played = dummy_cycles + shots
        stated.append(
            _Stack(
                name,
                one,
                sizes,
                cycles,
                played * sum(cycles),
                shots * max(cycles) if tr is None else tr,
                _own_period(
                    slices,
                    shots,
                    shot,
                    raster,
                    tr,
                    own_pair_tr if name in FIELD_PAIR else tr,
                    cycles,
                    inversion,
                ),
            )
        )
    return stated


def _own_period(slices, shots, shot, raster, tr, own, cycles, inversion=None):
    """Return the TR (s) a stack prescan plays at ``own`` (``None`` its shortest), ``cycles`` being its cycles at ``tr``."""
    if own is not None:
        return own
    if tr is not None:
        cycles = _cycles(
            {"n_slices": slices, "n_shots": shots, "tr": None, "n_frames": 1},
            shot,
            raster,
            inversion,
        )[1]
    return shots * max(cycles)


def _prescan_repetitions(a, calibration, stacks):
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
        shots = count_excitations(calibration)
        if -(-calibration.num_blocks // calibration.repetition()[0]) == shots:
            period = calibration.duration()[0] / shots
            stated.append(grad_repetition(calibration, "calibration", period))
    for stack in stacks:
        if stack.name != "field_forward":
            continue
        short = stack.shot
        if -(-short.num_blocks // short.repetition()[0]) != count_excitations(short):
            continue
        stated.append(
            grad_repetition(
                short,
                "field_pair",
                a["n_shots"] * max(stack.cycles),
                copies=max(stack.sizes),
                groups=a["n_shots"],
            )
        )
    return stated


def _shared_inversions(layout, n_shots, size, share):
    """Return the TR of a packet of ``size`` slices from the layout of one slice's ``n_shots`` shots.

    Each cycle plays a shot of every slice of the packet, and the fat
    inversion only before the first of every ``share`` of them.
    """
    instances = layout.instances
    per_shot = len(instances.definition) // n_shots
    uses = [
        instances.definitions[number].use for number in instances.definition[:per_shot]
    ]
    everything = list(range(per_shot))
    sharing = [k for k in everything if uses[k] != "inversion"]
    order = [
        k
        for _ in range(n_shots)
        for i in range(size)
        for k in (everything if i % share == 0 else sharing)
    ]
    return RfLayout(
        pp.RfInstances(
            instances.definitions,
            instances.definition[:per_shot][order],
            instances.amplitude[:per_shot][order],
        ),
        tuple(layout.control[k] for k in order),
        layout.period,
    )


def _inversion(design):
    """Return a design's ``FatInversion`` definition, ``None`` when it plays no fat inversion."""
    value = design.definitions.get("FatInversion")
    return None if value is None else [float(v) for v in value]


def _cycles(
    a: dict[str, Any], shot: float, raster: float, inversion=None
) -> tuple[list[int], list[float]]:
    """Return the slices of each packet, and the duration of one cycle of each.

    A cycle plays one shot of every slice of a packet, and a TR ``n_shots``
    cycles. Each shot is ``shot`` long; with ``inversion``, the
    ``FatInversion`` definition of a one-group design, consecutive shots
    share a fat inversion whose wait follows the fullest packet, as
    ``prepared_packets`` lays them out.

    Raises
    ------
    ValueError
        If the TR cannot hold the shots of one slice, or the slices of a
        volume when there is more than one frame.
    """
    n_slices, n_shots, tr = a["n_slices"], a["n_shots"], a["tr"]
    cycle = None if tr is None else tr / n_shots
    if inversion is None:
        sizes, cycles = packets(n_slices, cycle, shot, raster)
        least = shot
    else:
        duration, to_excitation, share, body = inversion
        share = int(share)
        _, prepared, dealt = prepared_packets(
            n_slices,
            cycle,
            body,
            duration,
            raster,
            share=share,
            inversion_to_excitation=to_excitation,
        )
        sizes = [len(packet) for packet in dealt]
        spans = [packet_span(size, prepared, body, share) for size in sizes]
        period = max(spans) if cycle is None else cycle
        cycles = [
            pp.round_to_raster(span + pp.round_to_raster(period - span, raster), raster)
            for span in spans
        ]
        least = packet_span(1, prepared, body, share)
    if a["n_frames"] > 1 and len(sizes) > 1:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms cannot hold the {n_slices} "
            f"excitations of a volume, {least * 1e3:.3f} ms each per shot"
        )
    if cycle is not None and pp.round_to_raster(cycle - least, raster) < 0:
        raise ValueError(
            f"the requested TR of {tr * 1e3:.3f} ms is shorter than the "
            f"{n_shots * least * 1e3:.3f} ms the shots of one slice take"
        )
    return sizes, cycles
