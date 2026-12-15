"""Measurements of a designed repetition that an evaluation reports: values achieved, RF and gradient layouts, scan counts."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

import numpy as np
import pypulseqpp as pp
from pypulseqpp import sequences

from ..design import RfLayout, SequencePlugin
from ..host import _memo
from ..protocol import ImagingMode, UIParam
from ..protocol._keys import ProtocolKey

_log = logging.getLogger("pulserver.design")


def _edge(n: int) -> int:
    """Return the undersampling at which a lattice of ``n`` lines plays its centre line and its first.

    The first line is the edge of k-space, where the phase encode is
    largest. A lattice is laid from the centre line, so at an undersampling
    of ``n // 2`` it holds lines ``0`` and ``n // 2``, and the last where
    ``n`` is odd.
    """
    return max(1, n // 2)


def edge_arguments(args: dict[str, Any], *axes: str) -> dict[str, Any]:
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
    drops or moves a line of it.

    Parameters
    ----------
    args : dict
        The arguments of the full design; ``n_<axis>`` is the matrix along each
        axis, and ``caipi_shift`` and ``sampling`` are reset where present.
    *axes : str
        The phase-encoding axes, such as ``"y"`` and ``"z"``.

    Returns
    -------
    dict
        Per axis the undersampling ``r<axis>`` that leaves the centre line and
        the first line, no calibration lines ``n_acs_<axis>`` and
        ``partial_fourier_<axis>`` of 1; to be merged over ``args``.

    Examples
    --------
    >>> from pulserver.tools import edge_arguments
    >>> edge_arguments({"n_y": 64, "n_z": 32}, "y", "z")
    {'ry': 32, 'n_acs_y': 0, 'partial_fourier_y': 1.0, 'rz': 16, 'n_acs_z': 0, 'partial_fourier_z': 1.0}
    """
    one: dict[str, Any] = {}
    for axis in axes:
        one |= {
            f"r{axis}": _edge(args[f"n_{axis}"]),
            f"n_acs_{axis}": 0,
            f"partial_fourier_{axis}": 1.0,
        }
    if "caipi_shift" in args:
        one["caipi_shift"] = 0
    if "sampling" in args:
        one["sampling"] = "lattice"
    return one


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


def pixel_bandwidth(main: pp.Sequence) -> float:
    """Return the pixel bandwidth in Hz of ``main``: the inverse of the window of its first ADC event outside a navigator.

    Parameters
    ----------
    main : pypulseqpp.Sequence
        The designed main sequence.

    Returns
    -------
    float
        Receive bandwidth across one readout pixel, in Hz.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.tools import pixel_bandwidth
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_adc(num_samples=128, dwell=4e-6, system=system))
    >>> round(pixel_bandwidth(seq), 2)
    1953.12
    """
    samples, dwell = first_readout(main)
    return 1.0 / (samples * dwell)


def readout_bandwidth(main: pp.Sequence) -> float:
    """Return the receiver bandwidth in Hz of ``main``: the inverse of the dwell time of its first ADC event outside a navigator.

    Parameters
    ----------
    main : pypulseqpp.Sequence
        The designed main sequence.

    Returns
    -------
    float
        Receiver bandwidth, in Hz, as the console shows it.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.tools import readout_bandwidth
    >>> system = pp.Opts()
    >>> seq = pp.Sequence(system)
    >>> _ = seq.add_block(pp.make_adc(num_samples=128, dwell=4e-6, system=system))
    >>> readout_bandwidth(seq)
    250000.0
    """
    return 1.0 / first_readout(main)[1]


def achieved_values(
    plugin: SequencePlugin, main: pp.Sequence
) -> dict[ProtocolKey, float]:
    """Return the values the design achieved of the entries the plugin declares.

    The echo time and the repetition time are the ``TE`` and ``TR``
    definitions of ``main`` (``EffectiveEchoTime`` takes precedence for
    contrast-equivalent FSE annotation), the receiver bandwidth the inverse of the dwell
    time of its first ADC event outside a navigator. A 2D sequence's slice
    thickness is its ``SliceThickness`` definition, and the requested one where
    it states none; a 3D sequence's is its slab, the ``z`` of its ``FOV``
    definition, over its locations, the ``z`` of its ``Matrix``.

    Parameters
    ----------
    plugin : SequencePlugin
        The plugin whose ``protocol`` names the entries to report.
    main : pypulseqpp.Sequence
        The designed main sequence.

    Returns
    -------
    dict
        Achieved value by key, for the ``TE``, ``TR``, ``BANDWIDTH`` and
        ``SLICE_THICKNESS`` entries the plugin declares: seconds, seconds, Hz
        and metres.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.design import SequencePlugin, TypeInFloat
    >>> from pulserver.protocol import UIParam
    >>> from pulserver.tools import achieved_values
    >>> system = pp.Opts()
    >>> main = pp.Sequence(system)
    >>> main.set_definition("TE", [5e-3])
    >>> main.set_definition("TR", [20e-3])
    >>> _ = main.add_block(pp.make_adc(num_samples=128, dwell=4e-6, system=system))
    >>> class Plugin(SequencePlugin):
    ...     protocol = {UIParam.TE: TypeInFloat("te", default=5.0), UIParam.TR: TypeInFloat("tr", default=20.0)}
    >>> values = achieved_values(Plugin(), main)
    >>> values[UIParam.TE], values[UIParam.TR]
    (0.005, 0.02)
    """
    values = {
        key: read(main) for key, read in _ACHIEVED.items() if key in plugin.protocol
    }
    if UIParam.SLICE_THICKNESS in plugin.protocol:
        definitions = main.definitions
        if plugin.protocol.get(UIParam.IMAGING_MODE) == ImagingMode.THREE_D:
            values[UIParam.SLICE_THICKNESS] = (
                definitions["FOV"][2] / definitions["Matrix"][2]
            )
        elif "SliceThickness" in definitions:
            values[UIParam.SLICE_THICKNESS] = definitions["SliceThickness"][0]
    return values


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


def heaviest_encoding(
    repetition: pp.Sequence,
    views: Callable[[], list[list[tuple[int, int] | None]]],
    n_y: int,
    n_z: int,
    encodes: tuple[int, ...],
    units_from: tuple[pp.Sequence, ...] = (),
    key: str | None = None,
) -> pp.Sequence:
    """Return a copy of ``repetition`` with its phase encodes rescaled to those of the heaviest train of ``views``.

    ``repetition`` is one train of the scan as its sequence function designs it,
    the ``k``-th ADC block reading the ``k``-th echo of a train. A view
    ``(line, partition)`` encodes ``ky = (line - n_y // 2) / (n_y / 2)`` and
    ``kz`` alike; ``None`` encodes the centre. The y and z gradients of the
    blocks at ``encodes``, offsets from each ADC block, are read as that
    echo's encodes: an event is one where events of its shape at that offset
    play in the echoes read on ``repetition`` and ``units_from`` (designs of the
    same sequence function whose echoes carry their views as ``LIN`` and
    ``PAR``), most of them at one amplitude per unit encode, and it plays
    that amplitude or none. An event of a shape read only on the other side
    of the ADC, the rewinder of the last echo, takes that unit negated. Every other gradient is kept as designed. The heaviest train is
    the one of most phase-encoding gradient energy: each axis' unit encode
    energy times the sum of its squared encodes. ``views`` returns the views
    of every train of the scan; under a warm design server the heaviest is
    kept for the calls after this one under ``key``, which names what the
    trains depend on, and the unit energies (``_memo``).
    The rescaled train is a new sequence, of the timing and RF of ``repetition``,
    which is left as designed.

    Parameters
    ----------
    repetition : pypulseqpp.Sequence
        One train as designed, one ADC block per echo.
    views : callable
        Returns the views of every train of the scan, one list per train.
    n_y, n_z : int
        Matrix along the two phase-encoding axes; the encodes are normalized
        to ``[-1, 1)`` about ``n // 2``.
    encodes : tuple of int
        Block offsets from each ADC block at which a phase encode plays.
    units_from : tuple of pypulseqpp.Sequence, default=()
        Further designs of the same sequence function whose ``LIN`` and
        ``PAR`` labels let more shapes of encode be read.
    key : str, default=None
        What the trains depend on, under which a warm design server keeps the
        heaviest one; ``None`` keeps nothing.

    Returns
    -------
    pypulseqpp.Sequence
        The rescaled train, with the definitions of ``repetition``.

    Raises
    ------
    ValueError
        If a train holds more views than ``repetition`` has echoes.

    Examples
    --------
    >>> import pypulseqpp as pp
    >>> from pulserver.tools import heaviest_encoding
    >>> system = pp.Opts()
    >>> n_y = 8
    >>> train = pp.Sequence(system)
    >>> for line in (5, 6):
    ...     ky = (line - n_y // 2) / (n_y / 2)
    ...     encode = pp.make_trapezoid(
    ...         channel="y", amplitude=ky * 1e5, flat_time=1e-3, rise_time=1e-4, system=system
    ...     )
    ...     _ = train.add_block(encode)
    ...     _ = train.add_block(
    ...         pp.make_adc(num_samples=64, dwell=4e-6, system=system),
    ...         pp.make_label("LIN", "SET", line),
    ...     )
    >>> views = lambda: [[(5, 0), (6, 0)], [(0, 0), (1, 0)]]
    >>> heaviest = heaviest_encoding(train, views, n_y=n_y, n_z=1, encodes=(-1,))
    >>> [round(heaviest.get_block(i).gy.amplitude) for i in (1, 3)]
    [-100000, -75000]
    """
    read: dict[tuple, list[tuple[Any, float]]] = {}
    for designed in (repetition, *units_from):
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
        heaviest = _heaviest(views(), n_y, n_z, energy["gy"], energy["gz"])
        if memo is not None:
            _memo.write(_HEAVIEST, memo, heaviest)
    adcs = _adc_blocks(repetition)
    if len(heaviest) > len(adcs):
        raise ValueError(
            f"a train of {len(heaviest)} views is longer than the {len(adcs)} echoes designed"
        )
    targets = [_view_encode(view, n_y, n_z) for view in heaviest]
    targets += [(0.0, 0.0)] * (len(adcs) - len(heaviest))
    replaced: dict[int, dict[str, Any]] = {}
    for k, adc, offset, axis, event, scale in _encode_events(
        repetition, n_y, n_z, encodes
    ):
        unit = _unit_at(units, offset, axis, _shape_key(event))
        if unit is None or not (
            event.amplitude == 0.0 or _same(event.amplitude, unit.amplitude * scale)
        ):
            continue
        target = targets[k][0 if axis == "gy" else 1]
        replaced.setdefault(adc + offset, {})[axis] = pp.scale_grad(unit, target)
    heaviest_train = pp.Sequence(repetition.system)
    for index in range(1, repetition.libraries().blocks.shape[0] + 1):
        block = repetition.get_block(index)
        if index in replaced:
            heaviest_train.add_block(*_block_events(block, replaced[index]))
        else:
            heaviest_train.add_block(block)
    heaviest_train.copy_definitions(repetition)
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


#: The entries of ``_memo`` the heaviest trains are.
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


def dummy_count(args: dict[str, Any], repetition_s: float) -> int:
    """Return the dummy repetitions the sequence function plays before acquiring.

    Its ``n_dummy``, or where that is ``None`` as many as bring its steady
    state within 1 % at a repetition every ``repetition_s``
    (:func:`pypulseqpp.sequences.steady_state_dummies`), at its flip angle or,
    without one, a spin echo's 90 degrees.

    Parameters
    ----------
    args : dict
        The arguments of the full design: ``n_dummy`` and ``flip_angle_deg``.
    repetition_s : float
        The repetition time in seconds.

    Returns
    -------
    int
        The number of dummy repetitions.

    Examples
    --------
    >>> from pulserver.tools import dummy_count
    >>> dummy_count({"n_dummy": 4}, 10e-3)
    4
    >>> dummy_count({"n_dummy": None, "flip_angle_deg": 15.0}, 5e-3) > 0
    True
    """
    if args.get("n_dummy") is not None:
        return int(args["n_dummy"])
    return sequences.steady_state_dummies(
        repetition_s, float(args.get("flip_angle_deg", 90.0))
    )


def slice_packets(
    n_slices: int, tr: float | None, shot: float, raster: float
) -> tuple[list[int], list[float]]:
    """Return the slices of each packet of a 2D scan, and the TR each packet plays at.

    A packet holds as many slices as one ``tr`` fits shots of ``shot``
    seconds; the slices are dealt round-robin into packets, so their sizes
    differ by one at most. The last shot of a packet is padded to ``tr`` on
    the block raster. Without a TR, one packet holds every slice and plays
    them back to back.

    Parameters
    ----------
    n_slices : int
        Slices of the prescription.
    tr : float or None
        Requested repetition time in seconds; ``None`` for the shortest.
    shot : float
        Duration of one slice's shot in seconds, a whole number of block
        rasters.
    raster : float
        Block duration raster in seconds.

    Returns
    -------
    sizes : list of int
        Slices of each packet.
    trs : list of float
        TR of each packet in seconds, a whole number of block rasters.

    Examples
    --------
    >>> from pulserver.tools import slice_packets
    >>> slice_packets(7, 50e-3, 12e-3, 10e-6)
    ([4, 3], [0.05, 0.05])
    >>> slice_packets(4, None, 10e-3, 10e-6)
    ([4], [0.04])
    """
    per_packet = n_slices if tr is None else max(1, int(tr / shot + 1e-9))
    sizes = []
    for packet in pp.make_slice_packets(n_slices, per_packet):
        sizes.append(len(packet))
    if tr is None:
        tr = max(sizes) * shot
    return sizes, [
        pp.round_to_raster(
            size * shot + pp.round_to_raster(tr - size * shot, raster), raster
        )
        for size in sizes
    ]
