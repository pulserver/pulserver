"""How long each shipped plugin's evaluation takes, and what its gradient layout adds.

A console waits on every validation, and the gradient layout a scanner costs
the heating from is built inside the evaluation. This measures, per shipped
plugin at its default protocol, the evaluation with the layout's repetitions
left out, with them, the time spent in the heaviest-repetition rule and the
time writing the ``[GradLayout]`` block, each the median of several warm
calls.

Usage: python scripts/grad_layout_timing.py [--runs N] [plugin ...]
"""

from __future__ import annotations

import argparse
import statistics
import time
from contextlib import contextmanager

from pulserver import _plugins
from pulserver.design import _grad, load_sequence_plugin
from pulserver.host._limits import design_system
from pulserver.protocol._wire import format_grad_layout

#: A plausible 7 T gradient coil; the cost is what is being measured.
LIMITS = {
    "B0": 7.0,
    "max_grad": 40.0,
    "grad_unit": "mT/m",
    "max_slew": 150.0,
    "slew_unit": "T/m/s",
}

_heaviest = _grad._heaviest


@contextmanager
def _without_layout():
    """Leave every repetition out of the layouts, as a plugin stating none does."""

    def refused(sequence):  # noqa: ARG001 -- the signature it stands in for
        raise ValueError("left out")

    _grad._heaviest = refused
    try:
        yield
    finally:
        _grad._heaviest = _heaviest


class _Clock:
    """The time spent finding heaviest repetitions, summed over a call."""

    def __init__(self) -> None:
        self.spent = 0.0

    def __enter__(self):
        def timed(sequence):
            started = time.perf_counter()
            try:
                return _heaviest(sequence)
            finally:
                self.spent += time.perf_counter() - started

        _grad._heaviest = timed
        return self

    def __exit__(self, *_):
        _grad._heaviest = _heaviest


def measure(name: str, runs: int) -> dict:
    plugin = load_sequence_plugin(_plugins.SEQUENCES / f"{name}.py")
    listing = plugin.listing()
    request = {key: p.value for key, p in listing.items() if p.editable}
    system = design_system(LIMITS)
    plugin.validate(system, request)
    today, total, building, writing = [], [], [], []
    for _ in range(runs):
        with _without_layout():
            started = time.perf_counter()
            plugin.validate(system, request)
            today.append(time.perf_counter() - started)
        with _Clock() as clock:
            started = time.perf_counter()
            validation = plugin.validate(system, request)
            total.append(time.perf_counter() - started)
        building.append(clock.spent)
        started = time.perf_counter()
        block = (
            ""
            if validation.grad_layout is None
            else format_grad_layout(validation.grad_layout)
        )
        writing.append(time.perf_counter() - started)
    layout = validation.grad_layout
    return {
        "plugin": name,
        "valid": validation.valid,
        "today_ms": 1e3 * statistics.median(today),
        "build_ms": 1e3 * statistics.median(building),
        "write_ms": 1e3 * statistics.median(writing),
        "total_ms": 1e3 * statistics.median(total),
        "bytes": len(block),
        "repetitions": []
        if layout is None
        else [
            f"{r.name}:{r.groups}x{r.copies}x{len(r.shape.time)}"
            for r in layout.repetitions
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("plugins", nargs="*")
    args = parser.parse_args()
    names = args.plugins or sorted(p.stem for p in _plugins.SEQUENCES.glob("*.py"))
    print(
        f"{'plugin':<28}{'evaluate':>10}{'with':>9}{'build':>9}{'write':>8}"
        f"{'bytes':>8}  layout (name:groups x copies x corners)"
    )
    for name in names:
        found = measure(name, args.runs)
        print(
            f"{found['plugin']:<28}{found['today_ms']:>8.1f}ms{found['total_ms']:>7.1f}ms"
            f"{found['build_ms']:>7.1f}ms"
            f"{found['write_ms']:>6.1f}ms{found['bytes']:>8}  "
            f"{' '.join(found['repetitions']) or '-'}"
            + ("" if found["valid"] else "  (invalid)"),
            flush=True,
        )


if __name__ == "__main__":
    main()
