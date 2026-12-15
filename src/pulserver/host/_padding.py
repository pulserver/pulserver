"""Whether lengthening a plugin's TR only lengthens the pure delay that closes each repetition, so a scanner may pad it without moving another timing."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np
import pypulseqpp as pp

from ..design import Protocol, SequencePlugin
from ..design._plugin import _hook
from ..protocol import UIParam
from ..protocol._keys import ProtocolKey

_log = logging.getLogger("pulserver.host")

#: The least TR step tried, in µs, and the fraction of the TR it is at least.
STEP_US = 100.0
STEP_FRACTION = 0.01

#: Longer steps tried, each this many times the last, where a step leaves
#: the TR the plugin plays unchanged.
WIDER = 4.0
TRIES = 3


def pads_tr(plugin: SequencePlugin, system: pp.Opts) -> bool:
    """Whether the plugin's TR is filled by the pure delay that closes each repetition.

    The plugin's default protocol is validated under ``system``, then
    designed with :meth:`~pulserver.design.SequencePlugin.generate` at the
    TR it resolves to and at that TR plus a step: :data:`STEP_FRACTION` of
    it and at least :data:`STEP_US`, on the block raster, widened by
    :data:`WIDER` up to :data:`TRIES` times while the plugin plays the same
    TR at both. The TR may be padded only where the two protocols resolve
    to the same values but the TR, and every file of the two designs times
    its blocks alike but its closing delays, the waits that close a
    repetition (:func:`_closing_delays_only`). A plugin without an editable
    TR, or whose default protocol is invalid or cannot be designed, pads
    none.
    """
    entry = plugin.listing().get(UIParam.TR)
    if entry is None or not entry.editable:
        return False
    request = {key: p.value for key, p in plugin.listing().items() if p.editable}
    try:
        shortest = plugin.validate(system, request)
        if not shortest.valid:
            _log.info("the TR of %s is not padded: %s", _name(plugin), shortest.info)
            return False
        tr = float(shortest.values[UIParam.TR])
        raster = 1e6 * float(system.block_duration_raster)
        step = max(STEP_US, STEP_FRACTION * tr)
        for _ in range(TRIES):
            step = raster * np.ceil(step / raster - 1e-9)
            found = _compared(plugin, system, shortest.values, tr, tr + step)
            if found is not None:
                return found
            step *= WIDER
    except Exception as error:
        _log.info("the TR of %s is not padded: %s", _name(plugin), error)
        return False
    _log.info("the TR of %s is not padded: a longer TR plays the same", _name(plugin))
    return False


def _compared(
    plugin: SequencePlugin,
    system: pp.Opts,
    values: Mapping[ProtocolKey, Any],
    tr: float,
    longer: float,
) -> bool | None:
    """Return whether the designs at ``tr`` and ``longer`` (µs) differ in the closing delays only; ``None`` where they play one TR."""
    validations = [
        plugin.validate(system, {**values, UIParam.TR: value}) for value in (tr, longer)
    ]
    if not all(validation.valid for validation in validations):
        _log.info("the TR of %s is not padded: a longer TR is invalid", _name(plugin))
        return False
    before, after = (dict(validation.values) for validation in validations)
    if before.pop(UIParam.TR) == after.pop(UIParam.TR):
        return None
    moved = sorted(str(key) for key in before if before[key] != after.get(key))
    if moved:
        _log.info(
            "the TR of %s is not padded: a longer TR moves %s", _name(plugin), moved
        )
        return False
    chains = [_chain(plugin, system, validation.values) for validation in validations]
    if len(chains[0]) != len(chains[1]):
        return False
    for index, (shorter, padded) in enumerate(zip(*chains, strict=True)):
        problem = _closing_delays_only(shorter, padded)
        if problem:
            _log.info(
                "the TR of %s is not padded: sequence %d %s",
                _name(plugin),
                index,
                problem,
            )
            return False
    return True


def _chain(
    plugin: SequencePlugin, system: pp.Opts, values: Mapping[ProtocolKey, Any]
) -> list[pp.Sequence]:
    protocol = Protocol.from_wire(plugin.protocol, values, system)
    built = _hook(plugin.generate, system, protocol, None)
    return [built] if isinstance(built, pp.Sequence) else list(built)


def _closing_delays_only(shorter: pp.Sequence, padded: pp.Sequence) -> str | None:
    """Return how the timing of ``padded`` differs from ``shorter``'s other than in its closing delays; ``None`` where it does not.

    A block's timing is its duration and the timing of each event it plays:
    the shape, centre and delay of its RF, the ramps, flat time, shape and
    delay of each gradient, and the samples, dwell and delay of its ADC, not
    their amplitudes, phases or frequencies. A closing delay is a block that
    plays nothing followed by one that plays RF, or ending the sequence; the
    closing delays of either may be any length or missing. The other blocks
    must match in timing from the last back; where one starts with more
    blocks, as more dummy repetitions at a shorter TR, those must read
    nothing out.
    """
    timed = _timings([shorter, padded])
    raster = float(shorter.block_duration_raster)
    kept = []
    for blocks, durations in timed:
        rows = np.column_stack((np.rint(durations / raster).astype(np.int64), blocks))
        pure = ~blocks.any(axis=1)
        closing = pure & np.append(blocks[1:, 0] > 0, True)
        kept.append(rows[~closing])
    a, b = kept
    count = min(len(a), len(b))
    if count and not np.array_equal(a[len(a) - count :], b[len(b) - count :]):
        tail = np.flatnonzero((a[len(a) - count :] != b[len(b) - count :]).any(axis=1))
        return (
            f"times block {count - int(tail[-1])} from its end otherwise, and it "
            "is not a closing delay"
        )
    extra = a[: len(a) - count] if len(a) > count else b[: len(b) - count]
    if extra[:, 5].any():
        return "reads out in blocks the other does not play"
    return None


def _timings(sequences: list[pp.Sequence]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return, per sequence, each block's RF, x, y, z gradient and ADC timing as numbers shared across ``sequences`` (0 for none), and its duration in s."""
    keys: dict[tuple, int] = {}

    def key(content: tuple) -> int:
        return keys.setdefault(content, len(keys) + 1)

    found = []
    for sequence in sequences:
        tables = sequence.libraries()
        shape = [0] + [
            key(("shape", int(s.num_samples), np.asarray(s.data).tobytes()))
            for s in tables.shapes
        ]

        def shaped(identifier: float, shape: list[int] = shape) -> int:
            return shape[int(identifier)] if identifier > 0 else 0

        # [RF]: amplitude, magnitude, phase and time shapes, centre, delay, ...
        rf = [0] + [
            key(("rf", shaped(r[1]), shaped(r[2]), shaped(r[3]), r[4], r[5]))
            for r in tables.rf
        ]
        gradients = np.zeros(
            1 + max([0, *tables.trapezoid_ids, *tables.arbitrary_gradient_ids]),
            dtype=np.int64,
        )
        # [TRAP]: amplitude, rise, flat, fall, delay.
        for identifier, r in zip(tables.trapezoid_ids, tables.trapezoids, strict=True):
            gradients[identifier] = key(("trap", *r[1:5]))
        # [GRADIENTS]: amplitude, first, last, shape, time shape, delay.
        for identifier, r in zip(
            tables.arbitrary_gradient_ids, tables.arbitrary_gradients, strict=True
        ):
            gradients[identifier] = key(
                ("grad", shaped(r[3]), shaped(r[4]) if r[4] > 0 else int(r[4]), r[5])
            )
        # [ADC]: samples, dwell, delay, ...
        adc = [0] + [key(("adc", *r[0:3])) for r in tables.adc]
        events = np.asarray(tables.blocks)
        blocks = np.column_stack(
            (
                np.asarray(rf, dtype=np.int64)[events[:, 0]],
                gradients[events[:, 1]],
                gradients[events[:, 2]],
                gradients[events[:, 3]],
                np.asarray(adc, dtype=np.int64)[events[:, 4]],
            )
        )
        found.append((blocks, np.asarray(tables.block_durations, dtype=float)))
    return found


def _name(plugin: SequencePlugin) -> str:
    return type(plugin).__name__
