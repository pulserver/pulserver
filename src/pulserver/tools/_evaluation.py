"""Measurements of a designed repetition that an evaluation reports: values achieved, RF and gradient layouts, scan counts."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences

from ..design import (
    GradRepetition,
    GradShape,
    RfLayout,
    SequencePlugin,
    StatedParam,
    _costs,
    _grad,
    design_period,
)
from ..host import _memo
from ..protocol import ImagingMode, ProtocolKey, UIParam

_log = logging.getLogger("pulserver.design")


def edge(n: int) -> int:
    """Return the undersampling at which a lattice of ``n`` lines plays its centre line and its first.

    The first line is the edge of k-space, where the phase encode is
    largest. A lattice is laid from the centre line, so at an undersampling
    of ``n // 2`` it holds lines ``0`` and ``n // 2``, and the last where
    ``n`` is odd.
    """
    return max(1, n // 2)


def extremes(args: dict[str, Any], *axes: str) -> dict[str, Any]:
    """Return the arguments that play, on each phase-encoding axis of ``axes``, the centre line and the edge of k-space.

    The views a sequence function then designs are few, and hold the
    largest phase encode of each axis, at one edge of k-space: the first
    line. The nerve response read on them is the scan's largest where the
    nerve model is the same on every axis, since no sign of an encode
    changes it. The other edge plays the same encodes reversed: on an oblique
    prescription, where a physical axis sums the logical ones, the scan can
    read more slew rate there, up to 11 % over random rotations, and at a
    given rotation up to about 19 % more amplitude on one axis (never more
    than the largest amplitude the representative reads at any rotation);
    the check of the generated design finds either; under
    elliptical sampling the views between the two axes are likewise not
    designed. The
    lattice is whole: no calibration region, partial Fourier or CAIPI shift
    drops or moves a line of it, and every echo reads the view's own
    partition: the partition blip of an echo shift is smaller than the
    flyback it plays under, so it leaves the repetition as it is.
    """
    one: dict[str, Any] = {}
    for axis in axes:
        one |= {
            f"r{axis}": edge(args[f"n_{axis}"]),
            f"n_acs_{axis}": 0,
            f"partial_fourier_{axis}": 1.0,
        }
    if "caipi_shift" in args:
        one["caipi_shift"] = 0
    if "echo_shift" in args:
        one["echo_shift"] = 0
    if "sampling" in args:
        one["sampling"] = "lattice"
    return one


#: The directions a readout turned about the slice axis is designed in: the
#: physical axis an oblique prescription puts most of a readout on reads, of
#: the nearest of them, the cosine of half their spacing, within 2 %.
DIRECTIONS = 8


def turned(count: int) -> int:
    """Return the undersampling at which ``count`` readouts spread evenly in angle leave :data:`DIRECTIONS` of them, or all where they are fewer."""
    return max(1, count // DIRECTIONS)


def repetitions_of(main: pp.Sequence) -> tuple[int, float]:
    """Return how many repetitions ``main`` plays and how long each lasts, in seconds.

    ``main`` plays whole repetitions of its ``TR`` definition and nothing
    else; the delay closing each is rounded to the block raster, so one lasts
    the definition or a raster more.
    """
    total = main.duration()[0]
    count = max(1, round(total / main.definitions["TR"][0]))
    return count, total / count


def first_readout(main: pp.Sequence) -> tuple[int, float]:
    """Return the samples and the dwell time in seconds of the first ADC event of ``main`` outside a navigator."""
    tables = main.libraries()
    played = tables.blocks[:, 4]
    adcs = played[played > 0]
    navigator = main.evaluate_labels(evolution="adc").get("NAV")
    if navigator is not None:
        adcs = adcs[np.asarray(navigator) == 0]
    row = tables.adc[adcs[0] - 1]
    return int(row[0]), float(row[1])


def _readout_bandwidth(main: pp.Sequence) -> float:
    """Return the receiver bandwidth in Hz of the first ADC event outside a navigator: the inverse of its dwell time."""
    return 1.0 / first_readout(main)[1]


def bandwidth_note(
    system: pp.Opts, requested_hz: float, samples: int, dwell: float
) -> str:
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


#: The entries that hold the value the design achieved, and where the main
#: sequence records it. A multi-echo sequence lists every echo time; the entry
#: holds the first.
_ACHIEVED: dict[ProtocolKey, Callable[[pp.Sequence], float]] = {
    UIParam.TE: lambda main: main.definitions.get(
        "EffectiveEchoTime", main.definitions["TE"]
    )[0],
    UIParam.TR: lambda main: main.definitions["TR"][0],
    UIParam.BANDWIDTH: _readout_bandwidth,
}


def pixel_bandwidth(samples: int, dwell: float) -> float:
    """Return the nominal pixel bandwidth (Hz), the inverse ADC window duration."""
    return 1.0 / (samples * dwell)


def achieved(plugin: SequencePlugin, main: pp.Sequence) -> dict[ProtocolKey, float]:
    """Return the values the design achieved of the entries the plugin declares.

    The echo time and the repetition time are the ``TE`` and ``TR``
    definitions of ``main`` (``EffectiveEchoTime`` takes precedence for
    contrast-equivalent FSE annotation), the receiver bandwidth the inverse of the dwell
    time of its first ADC event outside a navigator. A 2D sequence's slice
    thickness is its ``SliceThickness`` definition, and the requested one where
    it states none; a 3D sequence's is its slab, the ``z`` of its ``FOV``
    definition, over its locations, the ``z`` of its ``Matrix``.
    """
    values = {
        key: read(main) for key, read in _ACHIEVED.items() if key in plugin.protocol
    }
    if UIParam.SLICE_THICKNESS in plugin.protocol:
        definitions = main.definitions
        if three_d(plugin):
            values[UIParam.SLICE_THICKNESS] = (
                definitions["FOV"][2] / definitions["Matrix"][2]
            )
        elif "SliceThickness" in definitions:
            values[UIParam.SLICE_THICKNESS] = definitions["SliceThickness"][0]
    return values


def three_d(plugin: SequencePlugin) -> bool:
    """Whether a plugin states a 3D acquisition."""
    mode = plugin.protocol.get(UIParam.IMAGING_MODE)
    return isinstance(mode, StatedParam) and mode.value == ImagingMode.THREE_D


def rf_layout(
    main: pp.Sequence,
    *,
    start: float = 0.0,
    copies: int = 1,
    period: float | None = None,
    banded: bool = False,
) -> RfLayout:
    """Return the RF of the TR of ``main`` that begins ``start`` seconds into it.

    The TR holds the pulses whose centre lies within the ``TR`` definition of
    ``main`` from ``start``, ``copies`` times over, in play order, and its
    period is that definition unless ``period`` is given. The definitions are
    those the TR plays, numbered by first play in it; when ``banded``, those
    of the saturation pulses after the others, so a saturation band or a fat
    saturation placed or removed leaves the numbers of the others as the
    listing, made with every one placed, states them.
    """
    tr = main.definitions["TR"][0]
    tables = main.libraries()
    rf = tables.blocks[:, 0]
    pulses = np.flatnonzero(rf)
    starts = np.cumsum(tables.block_durations) - tables.block_durations
    centres = (
        starts[pulses] + tables.rf[rf[pulses] - 1, 5] + tables.rf[rf[pulses] - 1, 4]
    )
    in_tr = pulses[(centres >= start) & (centres < start + tr)]
    if in_tr.size == pulses.size:
        instances = main.rf_instances()
    else:
        one_tr = pp.Sequence(main.system)
        for index in in_tr:
            one_tr.add_block(main.get_block(int(index) + 1))
        instances = one_tr.rf_instances()
    definitions = instances.definitions
    order = sorted(
        range(len(definitions)),
        key=lambda d: (banded and definitions[d].use == "saturation", d),
    )
    number = np.argsort(order)
    instances = pp.RfInstances(
        tuple(definitions[d] for d in order),
        np.tile(number[instances.definition], copies),
        np.tile(instances.amplitude, copies),
    )
    return RfLayout(instances, tr if period is None else period)


def rf_power(layout: RfLayout) -> float:
    """Return the mean RF power of a layout over its period, in Hz².

    Each instance plays its peak, ``amplitude * peak_hz``, squared, times the
    integral of the squared magnitude of its definition's unit-peak waveform
    over its channels, by the trapezoidal rule over the sample times.
    """
    instances = layout.instances
    energy = np.array(
        [
            definition.peak_hz**2
            * sum(
                np.trapezoid(np.abs(channel) ** 2, definition.time)
                for channel in definition.waveform
            )
            for definition in instances.definitions
        ]
    )
    played = instances.amplitude**2 * energy[instances.definition]
    return float(np.sum(played) / layout.period)


def grad_repetition(
    sequence: pp.Sequence,
    name: str,
    period: float | None = None,
    *,
    copies: int = 1,
    groups: int = 1,
    duration: float | None = None,
) -> GradRepetition | None:
    """Return the heaviest repetition of ``sequence`` (:meth:`~pulserver.design.GradShape.heaviest`), ``groups`` groups of ``copies`` a ``period``.

    ``period`` is the copies' duration where omitted. ``duration`` states
    the repetition at that duration, its shortest, where ``sequence`` plays
    it longer and no gradient plays past it. A repetition that lasts up to
    one block raster more than its share of the period, the rounding of the
    delay closing it, is costed over its share where no gradient plays in
    that excess. ``None`` where ``sequence`` cannot be segmented or the
    period cannot hold the copies: the layout then leaves it out, and the
    check of the stored design costs its heating.
    """
    try:
        shape = _grad._heaviest(sequence)
        if duration is not None:
            shape = _shortened(shape, duration)
        if period is None:
            period = groups * copies * shape.duration
        share = period / (groups * copies)
        excess = shape.duration - share
        if 0 < excess <= sequence.system.block_duration_raster * (1 + 1e-9) and (
            shape.time.size == 0 or shape.time[-1] <= share
        ):
            shape = GradShape(shape.time, shape.gradient, share)
        _costs.note_subsequence(sequence, name, share)
        return GradRepetition(name, shape, period, copies, groups)
    except ValueError as error:
        _log.info("no gradient period is stated for %s: %s", name, error)
        return None


def heaviest_views(
    train: pp.Sequence,
    trains: Callable[[], list[list[tuple[int, int] | None]]],
    n_y: int,
    n_z: int,
    encodes: tuple[int, ...],
    units_from: tuple[pp.Sequence, ...] = (),
    key: str | None = None,
) -> pp.Sequence:
    """Return a copy of ``train`` with its phase encodes rescaled to those of the heaviest of ``trains``.

    ``train`` is one train of the scan as its sequence function designs it,
    the ``k``-th ADC block reading the ``k``-th echo of a train. A view
    ``(line, partition)`` encodes ``ky = (line - n_y // 2) / (n_y / 2)`` and
    ``kz`` alike; ``None`` encodes the centre. The y and z gradients of the
    blocks at ``encodes``, offsets from each ADC block, are read as that
    echo's encodes: an event is one where events of its shape at that offset
    play in the echoes read on ``train`` and ``units_from`` (designs of the
    same sequence function whose echoes carry their views as ``LIN`` and
    ``PAR``), most of them at one amplitude per unit encode, and it plays
    that amplitude or none. An event of a shape read only on the other side
    of the ADC, the rewinder of the last echo, takes that unit negated. Every other gradient is kept as designed. The heaviest train is
    the one of most phase-encoding gradient energy: each axis' unit encode
    energy times the sum of its squared encodes. ``trains`` returns the views
    of every train of the scan; under a warm design server the heaviest is
    kept for the calls after this one under ``key``, which names what the
    trains depend on, and the unit energies (:mod:`pulserver.host._memo`).
    The rescaled train is a new sequence, of the timing and RF of ``train``,
    which is left as designed.

    Raises
    ------
    ValueError
        If a train holds more views than ``train`` has echoes.
    """
    read: dict[tuple, list[tuple[Any, float]]] = {}
    for designed in (train, *units_from):
        for _k, _adc, offset, axis, event, scale in _encode_events(
            designed, n_y, n_z, encodes
        ):
            if scale != 0.0 and event.amplitude != 0.0:
                read.setdefault((offset, axis, _shape_key(event)), []).append(
                    (event, scale)
                )
    units = {key_: _unit(found) for key_, found in read.items()}
    energy = {"gy": 0.0, "gz": 0.0}
    for (_, axis, _), unit in units.items():
        energy[axis] += _grad_energy(unit)

    memo = (
        None
        if key is None
        else json.dumps([key, f"{energy['gy']:.6e}", f"{energy['gz']:.6e}"])
    )
    found_memo, kept = (False, None) if memo is None else _memo.read(_HEAVIEST, memo)
    if found_memo:
        heaviest = [None if view is None else tuple(view) for view in kept]
    else:
        heaviest = _heaviest(trains(), n_y, n_z, energy["gy"], energy["gz"])
        if memo is not None:
            _memo.write(_HEAVIEST, memo, heaviest)
    adcs = _adc_blocks(train)
    if len(heaviest) > len(adcs):
        raise ValueError(
            f"a train of {len(heaviest)} views is longer than the {len(adcs)} echoes designed"
        )
    targets = [_view_encode(view, n_y, n_z) for view in heaviest]
    targets += [(0.0, 0.0)] * (len(adcs) - len(heaviest))
    replaced: dict[int, dict[str, Any]] = {}
    for k, adc, offset, axis, event, scale in _encode_events(train, n_y, n_z, encodes):
        unit = _unit_at(units, offset, axis, _shape_key(event))
        if unit is None or not (
            event.amplitude == 0.0 or _same(event.amplitude, unit.amplitude * scale)
        ):
            continue
        target = targets[k][0 if axis == "gy" else 1]
        replaced.setdefault(adc + offset, {})[axis] = pp.scale_grad(unit, target)
    heaviest_train = pp.Sequence(train.system)
    for index in range(1, train.libraries().blocks.shape[0] + 1):
        block = train.get_block(index)
        if index in replaced:
            heaviest_train.add_block(*_block_events(block, replaced[index]))
        else:
            heaviest_train.add_block(block)
    heaviest_train.copy_definitions(train)
    return heaviest_train


def _encode_events(sequence, n_y, n_z, encodes):
    """Yield the echo, ADC block, offset, axis, y or z event and the echo's encode on that axis, of each block at ``encodes``."""
    labels = sequence.evaluate_labels(evolution="adc")
    lines, partitions = labels.get("LIN"), labels.get("PAR")
    for k, adc in enumerate(_adc_blocks(sequence)):
        scales = (
            _encode(lines, k, n_y) if lines is not None else 0.0,
            _encode(partitions, k, n_z) if partitions is not None else 0.0,
        )
        for offset in encodes:
            block = sequence.get_block(adc + offset)
            for axis, scale in zip(("gy", "gz"), scales, strict=True):
                event = getattr(block, axis)
                if event is not None:
                    yield k, adc, offset, axis, event, scale


def _unit(found: list[tuple[Any, float]]) -> Any:
    """Return the event of one unit encode that most of ``found`` play at their encode."""
    ratios = np.array([event.amplitude / scale for event, scale in found])
    agreeing = max(
        ([i for i, r in enumerate(ratios) if _same(r, ratio)] for ratio in ratios),
        key=len,
    )
    event, scale = max((found[i] for i in agreeing), key=lambda f: abs(f[1]))
    return pp.scale_grad(event, 1.0 / scale)


def _unit_at(units: dict[tuple, Any], offset: int, axis: str, shape: tuple) -> Any:
    """Return the unit encode of ``axis`` of ``shape`` at ``offset`` from the ADC, else that at another offset.

    An encode after the echo rewinds the one before it: a unit read on the
    other side of the ADC is negated. ``None`` where no offset has one.
    """
    if (offset, axis, shape) in units:
        return units[(offset, axis, shape)]
    for (other, other_axis, other_shape), unit in sorted(
        units.items(), key=lambda item: (item[0][0] * offset < 0, abs(item[0][0]))
    ):
        if other_axis == axis and other_shape == shape:
            return unit if other * offset > 0 else pp.scale_grad(unit, -1.0)
    return None


def _same(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b))


def _heaviest(trains, n_y, n_z, unit_y, unit_z) -> list[tuple[int, int] | None]:
    """Return the train of ``trains`` of most encode energy at the unit energies given."""
    length = max(len(views) for views in trains)
    encode = np.zeros((len(trains), length, 2))
    for t, views in enumerate(trains):
        for k, view in enumerate(views):
            encode[t, k] = _view_encode(view, n_y, n_z)
    energy = unit_y * np.sum(encode[..., 0] ** 2, 1) + unit_z * np.sum(
        encode[..., 1] ** 2, 1
    )
    return [
        None if v is None else tuple(int(i) for i in v)
        for v in trains[int(np.argmax(energy))]
    ]


#: The entries of :mod:`pulserver.host._memo` the heaviest trains are.
_HEAVIEST = "heaviest-train"


def _adc_blocks(sequence: pp.Sequence) -> list[int]:
    return [int(b) + 1 for b in np.nonzero(sequence.libraries().blocks[:, 4] > 0)[0]]


def _encode(values, k: int, n: int) -> float:
    return (int(values[k]) - n // 2) / (n / 2)


def _view_encode(
    view: tuple[int, int] | None, n_y: int, n_z: int
) -> tuple[float, float]:
    if view is None:
        return 0.0, 0.0
    return (view[0] - n_y // 2) / (n_y / 2), (view[1] - n_z // 2) / (n_z / 2)


def _shape_key(event) -> tuple:
    if event.type == "trap":
        times = (event.delay, event.rise_time, event.flat_time, event.fall_time)
        return ("trap", *np.round(np.asarray(times) * 1e7).astype(int).tolist())
    return (
        "grad",
        event.delay,
        tuple(np.round(np.asarray(event.tt) * 1e7).astype(int)),
    )


def _grad_energy(event) -> float:
    """Return the integral of the squared gradient of one event, in (Hz/m)² s."""
    if event.type == "trap":
        return event.amplitude**2 * (
            event.flat_time + (event.rise_time + event.fall_time) / 3.0
        )
    t, g = np.asarray(event.tt, float), np.asarray(event.waveform, float)
    a, b = g[:-1], g[1:]
    return float(np.sum(np.diff(t) * (a * a + a * b + b * b) / 3.0))


def _block_events(block, replaced: dict[str, Any]) -> list[Any]:
    events = [
        replaced.get(name, getattr(block, name))
        for name in ("rf", "gx", "gy", "gz", "adc", "soft_delay", "rotation", "rf_shim")
    ]
    events = [event for event in events if event is not None]
    events += list(block.label or [])
    events.append(pp.make_delay(block.block_duration))
    return events


def _shortened(shape: GradShape, duration: float) -> GradShape:
    """Return ``shape`` ending at ``duration``, the corners past it dropped.

    Raises
    ------
    ValueError
        If a gradient plays past ``duration``.
    """
    kept = shape.time <= duration * (1 + 1e-9)
    if np.any(shape.gradient[~kept]) or (
        kept.any() and np.any(shape.gradient[kept][-1])
    ):
        raise ValueError(
            f"a gradient plays past the repetition's shortest duration, {duration!r} s"
        )
    return GradShape(shape.time[kept], shape.gradient[kept], duration)


def count_excitations(sequence: pp.Sequence) -> int:
    """Return the excitation pulses ``sequence`` plays."""
    instances = sequence.rf_instances()
    return sum(
        instances.definitions[number].use == "excitation"
        for number in instances.definition
    )


#: Prescans of an EPI scan that image the whole stack or slab as volumes of
#: their own: the field pair and the single-band reference (SBRef).
STACK_PRESCANS = ("field_forward", "field_reversed", "sbref")
#: The field pair among them: it repeats at a period of its own, ``field_pair``,
#: which a scanner lengthens where the pair is over a limit
#: (:class:`pulserver.design.DesignPeriod`), so no layout of the TR states it.
FIELD_PAIR = ("field_forward", "field_reversed")


def stretched_pair(system: pp.Opts, given: Mapping[str, Any]) -> dict[str, Any]:
    """Return an EPI app's arguments with the field pair at no shorter a TR than a scanner asked back for ``field_pair``."""
    asked = design_period(system, "field_pair")
    if asked is None:
        return dict(given)
    return dict(given) | {
        "field_pair_tr": max(asked, given.get("field_pair_tr") or 0.0)
    }


def stack_prescans(chain: list[pp.Sequence]) -> list[pp.Sequence]:
    """Return the sequences of an EPI chain, main sequence last, named ``<scan>_<name>`` for a name of ``STACK_PRESCANS``."""
    stem = chain[-1].definitions["Name"]
    names = {f"{stem}_{name}" for name in STACK_PRESCANS}
    return [seq for seq in chain[:-1] if seq.definitions.get("Name") in names]


def packets(
    n_slices: int, cycle: float | None, shot: float, raster: float
) -> tuple[list[int], list[float]]:
    """Return the slices of each packet, and the duration of one cycle of each.

    As the shipped 2D sequences play them, the slices one ``cycle`` holds,
    one shot of ``shot`` seconds each, form a packet, the slices are dealt
    round-robin into packets, and the last shot of a packet is padded to the
    cycle on the block raster. Without a cycle one packet holds every slice.
    Each cycle is a whole number of block rasters.
    """
    per_packet = n_slices if cycle is None else max(1, int(cycle / shot + 1e-9))
    count = -(-n_slices // per_packet)
    sizes = [len(range(start, n_slices, count)) for start in range(count)]
    if cycle is None:
        cycle = max(sizes) * shot
    return sizes, [
        pp.round_to_raster(
            size * shot + pp.round_to_raster(cycle - size * shot, raster), raster
        )
        for size in sizes
    ]


def dummies(args: dict[str, Any], repetition_s: float) -> int:
    """Return the dummy repetitions the sequence function plays before acquiring.

    Its ``n_dummy``, or where that is ``None`` as many as bring its steady
    state within 1 % at a repetition every ``repetition_s``
    (:func:`pypulseqpp.sequences.steady_state_dummies`), at its flip angle or,
    without one, a spin echo's 90 degrees.
    """
    if args.get("n_dummy") is not None:
        return int(args["n_dummy"])
    return sequences.steady_state_dummies(
        repetition_s, float(args.get("flip_angle_deg", 90.0))
    )


def waved(args: dict[str, Any]) -> bool:
    """Whether the arguments play wave-encoding gradients, under which the calibration region is acquired again without them first."""
    return args.get("wave_amplitude", 0.0) > 0 and args.get("wave_cycles", 0) > 0


def axis_views(n: int, acceleration: int, n_acs: int, partial_fourier: float) -> int:
    """Return the lines a Cartesian axis of ``n`` plays: its calibration and imaging lines (:func:`pypulseqpp.make_cartesian_axis_sampling`)."""
    calibrating, imaging = pp.make_cartesian_axis_sampling(
        n, acceleration, n_acs, partial_fourier=partial_fourier
    )
    return len(calibrating) + len(imaging)


def nyquist_spokes(n: int) -> int:
    """Return the full spokes that sample a matrix of ``n`` at Nyquist."""
    return math.ceil(math.pi / 2 * n)
