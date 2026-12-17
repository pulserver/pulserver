"""The shipped scanner sequences design their events before the acquisition loop, so a longer scan designs nothing more."""

import collections
import sys

import pypulseqpp as pp
import pytest
from _host import LIMITS
from pypulseqpp import sequences

from pulserver import _plugins
from pulserver.design import Protocol, load_sequence_plugin
from pulserver.host._limits import design_system

SYSTEM = design_system(LIMITS)
SHIPPED = sorted(path.stem for path in _plugins.SEQUENCES.glob("*.py"))

#: Factories that only time, label, rotate, order or schedule; a loop may call them.
PLAYOUT = {
    "make_delay",
    "make_soft_delay",
    "make_label",
    "make_rotation",
    "make_trigger",
    "make_digital_output_pulse",
}
#: The factories that design an RF pulse, a gradient or an ADC event.
DESIGN = {
    name
    for name in dir(pp)
    if name.startswith("make_")
    and name not in PLAYOUT
    and not name.endswith(("_order", "_schedule", "_sampling", "_packets", "_trains"))
    and name not in {"make_epi_shot_offsets", "make_rf_shim"}
}
#: A small prescription by wire name; each repetition axis a sequence lists is doubled in turn.
SMALL = {"nx": 64, "ny": 32}
REPEATED = ("nslices", "num_frames", "ny")


def designs(plugin, wire) -> collections.Counter:
    """Count the outermost design-factory calls and module constructions ``plugin.generate`` makes."""
    listed = {
        key: entry.value for key, entry in plugin.listing().items() if entry.editable
    }
    protocol = Protocol.from_wire(plugin.protocol, {**listed, **wire}, SYSTEM)
    count = collections.Counter()
    designing = []

    def profile(frame, event, _):
        if event == "return":
            if designing and designing[-1] is frame:
                designing.pop()
            return
        if event != "call":
            return
        code = frame.f_code
        name = None
        if code.co_name in DESIGN and "pypulseq" in code.co_filename:
            name = code.co_name
        elif code.co_name == "__init__":
            module = frame.f_locals.get("self")
            if isinstance(module, sequences.SequenceModule):
                name = type(module).__name__
        if name is not None:
            if not designing:
                count[name] += 1
            designing.append(frame)

    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        plugin.generate(SYSTEM, protocol)
    finally:
        sys.setprofile(previous)
    return count


def _cases():
    for name in SHIPPED:
        listing = load_sequence_plugin(_plugins.SEQUENCES / f"{name}.py").listing()
        for axis in REPEATED:
            if axis in listing:
                yield pytest.param(name, axis, id=f"{name}-{axis}")


@pytest.mark.parametrize(("name", "axis"), list(_cases()))
def test_doubling_a_repetition_axis_designs_no_further_event(name, axis):
    plugin = load_sequence_plugin(_plugins.SEQUENCES / f"{name}.py")
    listing = plugin.listing()
    small = {key: value for key, value in SMALL.items() if key in listing}
    start = small.get(axis, listing[axis].value)
    once = designs(plugin, small)
    doubled = designs(plugin, {**small, axis: 2 * start})
    assert doubled == once
