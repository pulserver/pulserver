"""Per-module RF and gradient load of an evaluation, logged beside a scanner's own costs.

With ``PULSERVER_MODULE_COSTS`` set to anything but ``0``, every evaluation
logs, per module role, the RF load of its representative sequence's first
repetition and the gradient load of each subsequence's heaviest repetition
(:func:`note_subsequence`), from :func:`pypulseqpp.module_costs`. Otherwise
nothing is recorded or computed.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pypulseqpp as pp
from pypulseqpp import sequences

VARIABLE = "PULSERVER_MODULE_COSTS"

_log = logging.getLogger(__name__)


@dataclass
class _Recording:
    modules: list = field(default_factory=list)
    subsequences: list[tuple[str, pp.Sequence, float]] = field(default_factory=list)


_ACTIVE: contextvars.ContextVar[_Recording | None] = contextvars.ContextVar(
    "module_cost_recording", default=None
)


def enabled() -> bool:
    """Whether evaluations log their per-module load."""
    return os.environ.get(VARIABLE, "") not in ("", "0")


@contextlib.contextmanager
def recording() -> Iterator[_Recording | None]:
    """Record the modules and subsequences an evaluation designs; ``None`` where disabled."""
    if not enabled():
        yield None
        return
    held = _Recording()
    token = _ACTIVE.set(held)
    try:
        with sequences.record_modules() as modules:
            held.modules = modules
            yield held
    finally:
        _ACTIVE.reset(token)


def note_subsequence(sequence: pp.Sequence, name: str, share: float) -> None:
    """Record a subsequence costed at one repetition per ``share`` seconds, inside :func:`recording`."""
    held = _ACTIVE.get()
    if held is not None:
        held.subsequences.append((name, sequence, share))


def _repetitions(sequence: pp.Sequence) -> list[tuple[int, int]]:
    size, start = sequence.repetition()
    last = sequence.num_blocks
    return [
        (first, min(first + size - 1, last))
        for first in range(start, last + 1, size or 1)
    ]


def _heaviest(sequence: pp.Sequence, modules: list) -> dict[str | None, pp.ModuleCost]:
    """Return the module costs of the repetition of most gradient energy, the earliest on a tie."""
    best, most = {}, -1.0
    for block_range in _repetitions(sequence):
        costs = pp.module_costs(sequence, modules, block_range=block_range)
        energy = sum(sum(cost.grad_energy) for cost in costs.values())
        if energy > most:
            best, most = costs, energy
    return best


def _fields(cost: pp.ModuleCost) -> str:
    gx, gy, gz = cost.grad_energy
    return (
        f"rf_energy={cost.rf_energy:.6g} rf_peak={cost.rf_peak:.6g} "
        f"rf_time={cost.rf_time:.6g} grad_energy={gx:.6g},{gy:.6g},{gz:.6g} "
        f"grad_peak={cost.grad_peak:.6g} grad_time={cost.grad_time:.6g}"
    )


def log_costs(plugin: str, held: _Recording | None, evaluation: Any) -> None:
    """Log the per-module load of an evaluation recorded by :func:`recording`.

    One line per role: ``rf`` over the representative sequence's first
    repetition, with the RF layout's period, and one per subsequence over its
    heaviest repetition, with its share of the period. Energies are in Hz² s
    and (Hz/m)² s per channel axis, peaks in Hz and Hz/m, times in s.
    """
    if held is None:
        return
    entries: list[tuple[str, float | None, dict]] = []
    sequence = getattr(evaluation, "sequence", None)
    if sequence is not None and sequence.num_blocks:
        layout = evaluation.rf_layout
        period = getattr(layout, "period", None)
        first = _repetitions(sequence)[0]
        entries.append(("rf", period, pp.module_costs(sequence, held.modules, first)))
    for name, subsequence, share in held.subsequences:
        entries.append((name, share, _heaviest(subsequence, held.modules)))
    for name, period, costs in entries:
        for role, cost in costs.items():
            _log.info(
                "module cost %s %s %s period=%s %s",
                plugin,
                name,
                role,
                "-" if period is None else f"{period:.6g}",
                _fields(cost),
            )
