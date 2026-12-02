"""pypulseqpp's 2D gradient-echo EPI bound to the scanner UI."""

import functools
from typing import Any

import pypulseqpp as pp
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.epi2D_sequence import (
    CALIBRATIONS,
    NAVIGATOR_LINES,
    epi2d,
)

from pulserver._zoo._evaluation import (
    achieved,
    arguments,
    bandwidth_note,
    count_excitations,
    densest,
    dummies,
    first_readout,
    grad_repetition,
    packets,
    periodic,
    pixel_bandwidth,
    rf_layout,
    stack_prescans,
)
from pulserver._zoo._user import OPTIONS, OWN, user_entries
from pulserver.design import (
    BoolParam,
    Evaluation,
    FloatParam,
    GradLayout,
    IntParam,
    RfLayout,
    SequencePlugin,
    StatedParam,
    TimeParam,
    design_period,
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


class Epi2D(SequencePlugin):
    # Twofold readout oversampling keeps the ramp-sampled flat top within the
    # spacing of the readout field of view, so it can be resampled onto a grid.
    # The calibration and the field pair repeat at the periods a scanner asks
    # for their heating.
    app = periodic(
        functools.partial(
            epi2d,
            readout_oversampling=2.0,
            calibration=CALIBRATION,
            phase_reference=not NAVIGATOR,
            navigator_lines=NAVIGATOR_LINES if NAVIGATOR else 0,
        ),
        calibration="calibration_period",
        field_pair="field_pair_tr",
    )
    protocol = {
        UIParam.IMAGING_MODE: StatedParam(ImagingMode.TWO_D),
        # On by default: with the fat shifted many pixels along the phase
        # encode, an EPI without it shows the scalp over the brain.
        UIParam.FAT_SAT: BoolParam("fat_saturation", default=True),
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

    def evaluate(self, system, protocol):
        # A cycle plays one shot of every slice group of a packet, and a TR
        # the shots of a volume. The design of one group at the shortest TR
        # plays one cycle of that group per shot. The prescans repeat at their
        # own TR, which the console's does not set: where one plays more RF
        # power than a TR, the layout states its power. The gradient layout
        # costs a shot of that group over the TR, and a calibration shot of
        # it, at its shortest, over the period the scan's calibration plays.
        a = arguments(self, protocol)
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
        # The group designed plays its prescans at their shortest.
        for name, argument in _PERIODS.items():
            if design_period(system, name) is not None:
                one[argument] = None
        n_shots, n_frames = a["n_shots"], a["n_frames"]
        *prescans, volume = self.app(system, **(protocol.arguments | one))
        stem = volume.definitions["Name"]
        references = [
            seq for seq in prescans if seq.definitions["Name"] == f"{stem}_reference"
        ]
        volumes = len(references) + n_frames
        # The calibration, the field pair and the full-k reference play every
        # slice at their own shortest TR, so they are designed at the
        # prescription, and the layout states the prescan the scan plays.
        chain = list(self.app(system, **protocol.arguments))
        calibration = [
            seq
            for seq in chain[:-1]
            if seq.definitions["Name"] == f"{stem}_calibration"
        ]
        stack_volumes = stack_prescans(chain)
        shot = volume.definitions["TR"][0] / n_shots
        sizes, cycles = _cycles(
            a | {"n_slices": groups}, shot, system.block_duration_raster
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
        # The fat saturation is numbered after the excitation, so the
        # excitation keeps the number the listing, made with it on, gives it.
        layout = rf_layout(
            volume, scaled=True, copies=max(sizes), period=tr, banded=True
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
                played=chain[-1],
            )
        ]
        shots += _prescan_periods(a, prescans, chain, stem, system)
        return Evaluation(
            protocol.replace(values),
            played * sum(cycles)
            + sequences.duration(calibration)
            + sequences.duration(stack_volumes),
            info=bandwidth_note(
                system, a["readout_bandwidth_hz"], *first_readout(volume)
            ),
            rf_layout=densest(
                layout,
                *(
                    RfLayout.of(prescan, None)
                    for prescan in (*calibration, *stack_volumes)
                ),
            ),
            grad_layout=GradLayout.of(shots),
            sequence=volume,
            echo_spacing=volume.definitions["EchoSpacing"][0],
            pixel_bandwidth=pixel_bandwidth(*first_readout(volume)),
            frame_time=tr if n_frames > 1 else None,
        )


#: The prescans a scanner may lengthen the period of, by the design option
#: it asks under, and the argument of the sequence function that takes it.
_PERIODS = {"calibration": "calibration_period", "field_pair": "field_pair_tr"}


def _prescan_periods(a, prescans, chain, stem, system):
    """Return the gradient repetitions of the calibration and the field pair.

    Each is the heaviest shot of the prescan the group designed at its
    shortest, where each of its shots is one repetition: a shot unsampled in
    part is not, and is left to the check of the stored design. The
    calibration repeats every shot; the field pair plays, as the scan does,
    a cycle per shot of a slice, each the shots of a packet and its wait,
    single-band, over its own TR. The periods and the order a scanner costs
    are read from the prescans of ``chain``, as they play.
    """

    def named(sequences, name):
        found = [s for s in sequences if s.definitions["Name"] == f"{stem}_{name}"]
        return found[0] if found else None

    stated = []
    for name, played_name in (
        ("calibration", "calibration"),
        ("field_pair", "field_forward"),
    ):
        short, played = named(prescans, played_name), named(chain[:-1], played_name)
        if short is None or played is None:
            continue
        shots = count_excitations(short)
        if -(-short.num_blocks // short.repetition()[0]) != shots:
            continue
        if name == "calibration":
            period = played.duration()[0] / count_excitations(played)
            stated.append(grad_repetition(short, name, period, played=played))
            continue
        period = played.definitions["TR"][0]
        shot = short.duration()[0] / shots
        sizes, _ = packets(
            a["n_slices"],
            period / a["n_shots"],
            shot,
            system.block_duration_raster,
        )
        stated.append(
            grad_repetition(
                short,
                name,
                period,
                copies=max(sizes),
                groups=a["n_shots"],
                played=played,
            )
        )
    return stated


def _cycles(
    a: dict[str, Any], shot: float, raster: float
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
    n_slices, n_shots, tr = a["n_slices"], a["n_shots"], a["tr"]
    cycle = None if tr is None else tr / n_shots
    sizes, cycles = packets(n_slices, cycle, shot, raster)
    if a["n_frames"] > 1 and len(sizes) > 1:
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
