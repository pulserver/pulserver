"""The stateless design calls and the store of the designs they write."""

import hashlib
import logging
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest
from _host import ANY_ORIENTATION, FIXTURE_LIMITS, LIMITS, PLUGINS, VENDOR_IR
from _virtual import OBLIQUE

from pulserver import ir
from pulserver.host import DesignStore, design_id, design_identity, prune
from pulserver.host import _service as service
from pulserver.host._blocks import format_import, format_limits
from pulserver.host._store import scans
from pulserver.ir import _checks
from pulserver.protocol import (
    FOV_ROTATION,
    PROTOCOL_BEGIN,
    PROTOCOL_END,
    TEPreset,
    TRPreset,
    Validation,
    parse_listing,
    parse_validation,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sequences"
GRE = {"nx": 32, "ny": 32, "TE": 5000}

COUNTED = '''"""A function app that appends the TE it is called with to a file; its evaluation states the shortest TE without calling it."""

import os

import pypulseqpp as pp

from pulserver.design import Evaluation, SequencePlugin, TimeParam
from pulserver.protocol import TEPreset, UIParam

SHORTEST_TE = 2.5e-3


def counted(system, te: float | None = 8e-3):
    with open(os.environ["PULSERVER_CALLS"], "a") as log:
        log.write(f"{te!r}\\n")
    te = SHORTEST_TE if te is None else te
    seq = pp.Sequence(system)
    seq.add_block(pp.make_delay(te))
    return seq


class Counted(SequencePlugin):
    app = counted
    protocol = {
        UIParam.TE: TimeParam(
            "te", range_min=1000, range_max=80000, presets={TEPreset.MINIMUM: None}
        )
    }

    def evaluate(self, system, protocol):
        te = protocol[UIParam.TE]
        shortest = SHORTEST_TE if te is None else te
        return Evaluation(protocol.replace({UIParam.TE: shortest}))
'''

EVALUATING = '''"""A function app; its evaluation rejects 80 lines, fails on 13 and states a scan time for 20."""

import pypulseqpp as pp

from pulserver.design import Evaluation, IntParam, SequencePlugin
from pulserver.protocol import UIParam


def delays(system, nx=8):
    seq = pp.Sequence(system)
    for _ in range(nx):
        seq.add_block(pp.make_delay(1e-3))
    return seq


class Evaluating(SequencePlugin):
    app = delays
    protocol = {UIParam.NX: IntParam("nx", range_max=100)}

    def evaluate(self, system, protocol):
        lines = protocol[UIParam.NX]
        if lines == 80:
            raise ValueError("80 lines do not fit the receiver buffer")
        if lines == 13:
            raise TypeError("a defect in the evaluation")
        if lines == 20:
            return Evaluation(protocol, 20e-3, "a note shown with the protocol")
        return super().evaluate(system, protocol)
'''

CHAINED = '''"""A function app returning a calibration and the scan: a chain of two sequences."""

import pypulseqpp as pp

from pulserver.design import IntParam, SequencePlugin
from pulserver.protocol import UIParam


def chain(system, nx=8):
    calibration, scan = pp.Sequence(system), pp.Sequence(system)
    calibration.add_block(pp.make_delay(1e-3))
    for _ in range(nx):
        scan.add_block(pp.make_delay(2e-3))
    return [calibration, scan]


class Chained(SequencePlugin):
    app = chain
    protocol = {UIParam.NX: IntParam("nx", range_max=100)}
'''

HELPER = """import pypulseqpp as pp


def delays(system, nx=8):
    seq = pp.Sequence(system)
    for _ in range(nx):
        seq.add_block(pp.make_delay(1e-3))
    return seq
"""

PARTIAL = '''"""A function app that is a partial of a function in another file."""

import functools
import importlib.util
from pathlib import Path

from pulserver.design import IntParam, SequencePlugin
from pulserver.protocol import UIParam

spec = importlib.util.spec_from_file_location(
    "delay_helper", Path(__file__).with_name("delay_helper.py")
)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class Partial(SequencePlugin):
    app = functools.partial(helper.delays, nx=4)
    protocol = {UIParam.NX: IntParam("nx", range_max=100)}
'''


EXAM_READING = '''"""A function app whose evaluation and design read the B0 map of the exam."""

import pypulseqpp as pp

from pulserver.design import Evaluation, IntParam, SequencePlugin, load_exam
from pulserver.protocol import UIParam


def delays(system, nx=8):
    seq = pp.Sequence(system)
    for _ in range(nx):
        seq.add_block(pp.make_delay(1e-3))
    return seq


class ExamReading(SequencePlugin):
    app = delays
    protocol = {UIParam.NX: IntParam("nx", range_max=100)}

    def evaluate(self, system, protocol, exam=None):
        note = "no exam" if exam is None else f"b0 {load_exam(exam)['b0_map']}"
        return Evaluation(protocol, 0.0, note)

    def generate(self, system, protocol, exam=None):
        nx = protocol.arguments["nx"]
        if exam is not None:
            nx += load_exam(exam)["b0_map"]
        return delays(system, nx)
'''


STREAMED = '''"""A function app playing another gradient wave each TR, which a slow playout cannot load at its shortest TR."""

import numpy as np
import pypulseqpp as pp

from pulserver.design import Evaluation, SequencePlugin, TimeParam
from pulserver.protocol import TRPreset, UIParam

SHORTEST_TR = 2e-3
REPETITIONS = 6


def streamed(system, tr: float | None = None):
    tr = SHORTEST_TR if tr is None else tr
    seq = pp.Sequence(system)
    # A wave of 1 ms.
    samples = round(1e-3 / system.grad_raster_time)
    shape = np.sin(np.pi * (np.arange(samples) + 0.5) / samples)
    for n in range(REPETITIONS):
        wave = pp.make_arbitrary_grad(
            "x", 1e5 * shape ** (n + 1), first=0.0, last=0.0, system=system
        )
        seq.add_block(wave)
        seq.add_block(pp.make_delay(tr - pp.calc_duration(wave)))
    seq.set_definition("TR", tr)
    return seq


class Streamed(SequencePlugin):
    app = streamed
    protocol = {
        UIParam.TR: TimeParam(
            "tr", range_min=1000, range_max=100000, presets={TRPreset.MINIMUM: None}
        )
    }

    def evaluate(self, system, protocol):
        tr = protocol[UIParam.TR]
        tr = SHORTEST_TR if tr is None else tr
        return Evaluation(protocol.replace({UIParam.TR: tr}), REPETITIONS * tr)
'''

#: A playout holding two of its waves at once, each loaded in 2 ms where the
#: shortest TR leaves 1 ms.
STREAMING = LIMITS | {
    "grad_raster_time": 4e-6,
    "block_duration_raster": 4e-6,
    "ir_wave_max_samples": 600,
    "ir_wave_raster_us": 4,
    "ir_wave_load_us_per_sample": 8.0,
    "ir_wave_headroom": 0.5,
    "ir_wave_slots": 2,
}


def block(values):
    lines = [f"{name}: {value}" for name, value in values.items()]
    return "\n".join([PROTOCOL_BEGIN, *lines, PROTOCOL_END]) + "\n"


@pytest.fixture
def store(tmp_path):
    return DesignStore(tmp_path / "designs", "scan")


def another_scan(store, name="other"):
    """Another scan of the store's root, for a design that must not replace the first."""
    return DesignStore(store.root, name)


@pytest.fixture
def function_plugins(tmp_path):
    """A plugin directory holding the function-app plugins ``evaluating`` and ``chained``."""
    plugins = tmp_path / "function_plugins"
    plugins.mkdir()
    (plugins / "evaluating.py").write_text(EVALUATING)
    (plugins / "chained.py").write_text(CHAINED)
    return plugins


def generate(store, plugin, values, limits=LIMITS, plugins=PLUGINS):
    return service.call(
        "generate",
        plugins=plugins,
        plugin=plugin,
        limits=limits,
        block=block(values),
        store=store,
    )


def validate(plugins, plugin, values, limits=LIMITS):
    return service.call(
        "validate",
        plugins=plugins,
        plugin=plugin,
        limits=limits,
        block=block(values),
    )


def imported(
    store, path, offset_mm=None, rotation=None, limits=FIXTURE_LIMITS, averages=1
):
    return service.call(
        "import",
        limits=limits,
        block=format_import(path, offset_mm, rotation, averages),
        store=store,
    )


def generated(reply):
    status, text = reply
    assert status == 0, text
    word, design = text.split()
    assert word in ("GENERATED", "IMPORTED")
    return design


def test_one_resolved_protocol_is_one_design(store):
    designs = [
        generated(generate(store, "tiny", {"TE": value}))
        for value in (TEPreset.MINIMUM, TEPreset.MINIMUM, 2500)
    ]
    assert len(set(designs)) == 1
    assert generated(generate(another_scan(store), "tiny", {"TE": 10000})) != designs[0]
    directory = store.directory(designs[0])
    assert sorted(p.name for p in directory.iterdir()) == [
        "manifest.json",
        "resolved.protocol",
        "sequence.pseg",
        "sequence.seq",
    ]
    assert "TE: 2500" in (directory / "resolved.protocol").read_text()


def test_a_request_is_generated_once_whether_or_not_it_resolves_to_itself(
    tmp_path, store, monkeypatch
):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "counted.py").write_text(COUNTED)
    log = tmp_path / "calls"
    monkeypatch.setenv("PULSERVER_CALLS", str(log))

    def calls(values):
        log.write_text("")
        generated(generate(store, "counted", values, plugins=plugins))
        return log.read_text().split()

    assert calls({"TE": 5000}) == ["0.005"]
    # A preset resolves to a time, and the design is made from the time.
    assert calls({"TE": TEPreset.MINIMUM}) == ["0.0025"]


def test_a_manifest_records_what_the_design_depends_on(store):
    design = generated(generate(store, "gre2d", GRE))
    manifest = store.manifest(design)
    assert manifest["id"] == design == design_id(manifest["identity"])
    assert manifest["plugin"] == "gre2d"
    assert manifest["limits"] == LIMITS
    assert manifest["versions"]["pypulseqpp"] == pp.__version__
    assert manifest["scan_time"] > 0
    directory = store.directory(design)
    for name, digest in manifest["files"].items():
        assert digest == hashlib.sha256((directory / name).read_bytes()).hexdigest()
    assert sorted(manifest["files"]) == [
        "resolved.protocol",
        "sequence.pseg",
        "sequence.seq",
    ]


def test_a_stored_manifest_names_no_reconstruction(store):
    designed = generated(generate(store, "gre2d", {"nx": 32, "ny": 16, "TE": 5000}))
    copies = another_scan(store)
    copied = generated(imported(copies, FIXTURES / "dedup_gre_pair.seq"))
    assert "recon" not in store.manifest(designed)
    assert "recon" not in copies.manifest(copied)


def test_a_plugin_declaring_recon_is_warned_and_ignored(tmp_path, store):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "declared.py").write_text(
        (PLUGINS / "tiny.py")
        .read_text()
        .replace("    app = tiny\n", "    app = tiny\n    recon = 'crash'\n")
    )
    with pytest.warns(DeprecationWarning, match="recon"):
        design = generated(generate(store, "declared", {"TE": 5000}, plugins=plugins))
    assert "recon" not in store.manifest(design)


def test_an_edited_plugin_is_another_design_of_the_same_protocol(tmp_path, store):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    plugin = plugins / "tiny.py"
    shutil.copyfile(PLUGINS / "tiny.py", plugin)
    first = generated(generate(store, "tiny", {"TE": 8000}, plugins=plugins))
    plugin.write_text(
        plugin.read_text().replace(
            "seq.add_block(pp.make_delay(te))",
            "seq.add_block(pp.make_delay(te))\n        seq.add_block(pp.make_delay(te))",
        )
    )
    stat = plugin.stat()
    os.utime(plugin, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    edited = another_scan(store)
    second = generated(generate(edited, "tiny", {"TE": 8000}, plugins=plugins))
    assert second != first
    written = []
    for scan, design in ((store, first), (edited, second)):
        sequence = pp.Sequence()
        sequence.read(scan.directory(design) / "sequence.seq")
        written.append(sequence.num_blocks)
    assert written[1] == 2 * written[0]


def test_a_package_file_replaced_in_place_is_another_design_of_the_same_protocol(
    tmp_path, store, monkeypatch
):
    package = tmp_path / "package"
    (package / "readout").mkdir(parents=True)
    module = package / "readout" / "bssfp.py"
    module.write_text("SPAN = 1\n")
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "stale.py").write_text("ignored\n")
    monkeypatch.setattr(service, "_designing_packages", lambda: (package,))
    first = generated(generate(store, "tiny", {"TE": 8000}))
    assert (
        generated(generate(another_scan(store, "same"), "tiny", {"TE": 8000})) == first
    )
    (package / "__pycache__" / "stale.py").write_text("changed\n")
    assert (
        generated(generate(another_scan(store, "cache"), "tiny", {"TE": 8000})) == first
    )
    module.write_text("SPAN = 2\n")
    assert generated(generate(another_scan(store), "tiny", {"TE": 8000})) != first


def test_an_invalid_protocol_is_an_error_and_stores_nothing(store):
    status, text = generate(store, "tiny", {"TE": 1000})
    assert status == 1
    assert text.startswith("ERROR ") and "shorter than" in text
    assert not list(store)
    assert not any(store.path.iterdir())


@pytest.mark.parametrize(
    ("nx", "level", "info", "logged"),
    [
        pytest.param(
            80,
            logging.WARNING,
            "80 lines do not fit the receiver buffer",
            "Evaluating.evaluate: 80 lines do not fit the receiver buffer",
            id="expected-rejection",
        ),
        pytest.param(
            13,
            logging.ERROR,
            "TypeError in Evaluating.evaluate",
            "TypeError: a defect in the evaluation",
            id="unexpected-error",
        ),
    ],
)
def test_an_evaluate_error_is_an_invalid_protocol(
    function_plugins, caplog, nx, level, info, logged
):
    with caplog.at_level(logging.WARNING, logger="pulserver.design"):
        status, reply = validate(function_plugins, "evaluating", {"nx": nx})

    assert status == 0
    assert reply.startswith(f"INVALID\nINFO {info}\n")
    assert f"nx: {nx}\n" in reply
    [record] = caplog.records
    assert (record.name, record.levelno) == ("pulserver.design", level)
    assert logged in caplog.text
    # An expected rejection is answered at every validation the operator
    # makes, so it carries its traceback only at DEBUG.
    assert ("Traceback" in caplog.text) == (level == logging.ERROR)


def test_a_zero_duration_is_valid_and_sent_as_unknown(function_plugins, store):
    status, reply = validate(function_plugins, "evaluating", {"nx": 8})
    assert (status, reply.split("\n")[:2]) == (0, ["VALID ?", "INFO "])

    design = generated(
        generate(store, "evaluating", {"nx": 8}, plugins=function_plugins)
    )
    assert store.manifest(design)["scan_time"] is None


def test_a_valid_reply_carries_the_duration_and_note_of_the_evaluation(
    function_plugins,
):
    status, reply = validate(function_plugins, "evaluating", {"nx": 20})
    assert status == 0
    assert reply.startswith("VALID 0.02\nINFO a note shown with the protocol\n")


def test_a_function_app_is_designed_into_a_stored_design(function_plugins, store):
    def designed(nx, scan=store):
        return generated(
            generate(scan, "evaluating", {"nx": nx}, plugins=function_plugins)
        )

    design = designed(8)
    assert designed(8) == design
    assert designed(9, another_scan(store)) != design
    written = store.directory(design) / "sequence.seq"
    assert b"[BLOCKS]" not in written.read_bytes()
    assert pp.io.read(written).duration()[0] == pytest.approx(8e-3)


def test_a_chain_returned_by_a_function_app_is_one_stored_design(
    function_plugins, store
):
    design = generated(generate(store, "chained", {"nx": 4}, plugins=function_plugins))
    directory = store.directory(design)
    assert sorted(store.manifest(design)["files"]) == [
        "resolved.protocol",
        "sequence.pseg",
        "sequence.seq",
        "sequence_main.seq",
    ]
    first = pp.io.read(directory / "sequence.seq")
    assert first.get_definition("NextSequence") == "sequence_main.seq"
    scan = pp.io.read(directory / "sequence_main.seq")
    assert scan.duration()[0] == pytest.approx(4 * 2e-3)


def test_a_partial_app_is_covered_by_the_source_file_of_its_function(tmp_path, store):
    plugins = tmp_path / "partial_plugins"
    plugins.mkdir()
    helper, plugin = plugins / "delay_helper.py", plugins / "partial.py"
    helper.write_text(HELPER)
    plugin.write_text(PARTIAL)
    first = generated(generate(store, "partial", {}, plugins=plugins))

    helper.write_text(HELPER.replace("1e-3", "0.002"))
    stat = plugin.stat()
    os.utime(plugin, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    edited = another_scan(store)
    second = generated(generate(edited, "partial", {}, plugins=plugins))

    assert second != first
    durations = [
        pp.io.read(scan.directory(design) / "sequence.seq").duration()[0]
        for scan, design in ((store, first), (edited, second))
    ]
    assert durations == [pytest.approx(4e-3), pytest.approx(8e-3)]


def test_a_design_carries_its_cache_tagged_with_the_vendor(store):
    design = generated(
        generate(store, "tiny", {"TE": 8000}, limits={**LIMITS, **VENDOR_IR})
    )
    directory = store.directory(design)
    assert (directory / "sequence.cache").is_file()
    vendor = struct.unpack("<6i", (directory / "sequence.cache").read_bytes()[:24])[4]
    assert vendor == 5


def test_a_design_is_written_in_the_binary_form(store):
    design = generated(generate(store, "tiny", {"TE": 8000}))
    written = store.directory(design) / "sequence.seq"
    assert b"[BLOCKS]" not in written.read_bytes()
    sequence = pp.Sequence()
    sequence.read(written, verify=True)
    assert sequence.num_blocks


def test_a_prescribed_offset_is_a_design_of_its_own(store):
    designed = generated(generate(store, "gre2d", GRE))
    shifted = another_scan(store)
    moved = generated(generate(shifted, "gre2d", {**GRE, "fov_offset_y": 20.0}))
    assert moved != designed
    assert generated(generate(store, "gre2d", {**GRE, "fov_offset_y": 0.0})) == designed
    one, other = store.directory(designed), shifted.directory(moved)
    assert (one / "sequence.seq").read_bytes() == (other / "sequence.seq").read_bytes()
    assert (one / "sequence.pseg").read_bytes() != (
        other / "sequence.pseg"
    ).read_bytes()


def test_a_design_beyond_the_scanner_limits_is_refused_and_stores_nothing(store):
    assert service.call(
        "validate", plugins=PLUGINS, plugin="strong", limits=LIMITS, block=block({})
    )[1].startswith("VALID")
    status, text = generate(store, "strong", {})
    assert status == 1
    assert "gradient amplitude of 60.0 mT/m on x" in text
    assert not any(store.path.iterdir())


def test_an_oblique_design_is_held_under_the_design_limits_and_checked_against_the_scanners(
    store,
):
    oblique = {**GRE, **dict(zip(FOV_ROTATION, OBLIQUE.ravel(), strict=True))}
    derated = {
        "max_grad": ANY_ORIENTATION["design_max_grad"],
        "max_slew": ANY_ORIENTATION["design_max_slew"],
    }
    for limits in (LIMITS, {**LIMITS, **derated}):
        lowered = store.manifest(
            generated(generate(store, "gre2d", oblique, limits=limits))
        )
        assert lowered["slew_passes"] >= 1
        assert lowered["design_max_slew_t_per_m_per_s"] < 0.9 * LIMITS["max_slew"]
    design = generated(generate(store, "gre2d", oblique, limits=ANY_ORIENTATION))
    assert store.manifest(design)["limits"] == ANY_ORIENTATION
    assert store.manifest(design)["slew_passes"] == 0


def test_a_request_is_validated_under_the_design_limits(store):
    listed = service.call("list", plugins=PLUGINS, plugin="gre2d")[1]
    listing = parse_listing(listed.split("\n", 1)[1])
    request = block({**GRE, "TE": TEPreset.MINIMUM})
    shortest = {}
    for name, limits in (("scanner", LIMITS), ("design", ANY_ORIENTATION)):
        reply = service.call(
            "validate", plugins=PLUGINS, plugin="gre2d", limits=limits, block=request
        )[1]
        shortest[name] = parse_validation(reply, listing).values["TE"]
    assert shortest["design"] > shortest["scanner"]
    generated(
        generate(
            store, "gre2d", {**GRE, "TE": shortest["design"]}, limits=ANY_ORIENTATION
        )
    )


def test_a_design_is_one_of_the_peak_b1_limit_it_was_made_under(store):
    free = generated(generate(store, "tiny", {"TE": 8000}))
    limited = {**LIMITS, "max_b1": 11.2}
    held = generated(generate(store, "tiny", {"TE": 8000}, limits=limited))
    assert held != free
    assert store.manifest(held)["limits"] == limited
    assert generated(generate(store, "tiny", {"TE": 8000}, limits=limited)) == held


def test_a_request_is_validated_and_designed_under_the_peak_b1_limit(store):
    """A limit below the excitation's peak lengthens the pulse, and the shortest TE with it."""
    listed = service.call("list", plugins=PLUGINS, plugin="gre2d")[1]
    listing = parse_listing(listed.split("\n", 1)[1])
    request = block({**GRE, "TE": TEPreset.MINIMUM})
    limited = {**LIMITS, "max_b1": 0.5}
    shortest = {
        name: parse_validation(
            service.call(
                "validate",
                plugins=PLUGINS,
                plugin="gre2d",
                limits=limits,
                block=request,
            )[1],
            listing,
        ).values["TE"]
        for name, limits in (("free", LIMITS), ("limited", limited))
    }
    assert shortest["limited"] > shortest["free"]
    design = generated(
        generate(store, "gre2d", {**GRE, "TE": shortest["limited"]}, limits=limited)
    )
    seq = pp.io.read(store.directory(design) / "sequence.seq")
    peaks = [
        np.abs(seq.get_block(n).rf.signal).max()
        for n in range(1, seq.num_blocks + 1)
        if seq.get_block(n).rf is not None
    ]
    assert peaks
    # The design keeps its margin below the limit the scanner sent.
    assert max(peaks) <= pp.MAX_B1_DERATE * pp.Opts(**limited).max_b1 * (1 + 1e-6)


def test_a_request_is_validated_and_designed_under_a_lowered_design_peak_b1(store):
    """A design limit below the coil's lengthens the pulse as a coil limit would, and every file records it."""
    listed = service.call("list", plugins=PLUGINS, plugin="gre2d")[1]
    listing = parse_listing(listed.split("\n", 1)[1])
    request = block({**GRE, "TE": TEPreset.MINIMUM})
    coil = {**LIMITS, "max_b1": 25.0}
    lowered = {**coil, "design_max_b1": 0.5}
    shortest = {
        name: parse_validation(
            service.call(
                "validate",
                plugins=PLUGINS,
                plugin="gre2d",
                limits=limits,
                block=request,
            )[1],
            listing,
        ).values["TE"]
        for name, limits in (("coil", coil), ("lowered", lowered))
    }
    assert shortest["lowered"] > shortest["coil"]
    design = generated(
        generate(store, "gre2d", {**GRE, "TE": shortest["lowered"]}, limits=lowered)
    )
    seq = pp.io.read(store.directory(design) / "sequence.seq")
    peaks = [
        np.abs(seq.get_block(n).rf.signal).max()
        for n in range(1, seq.num_blocks + 1)
        if seq.get_block(n).rf is not None
    ]
    held = pp.MAX_B1_DERATE * 0.5
    assert max(peaks) / seq.system.gamma * 1e6 <= held * (1 + 1e-6)
    assert seq.definitions["DesignMaxB1"][0] == pytest.approx(held)
    assert store.manifest(design)["design_max_b1_ut"] == pytest.approx(held)


def test_a_module_peak_b1_ceiling_lengthens_the_pulse_of_that_module_only(store):
    """A ceiling for the excitation module caps its pulse below the scan-wide peak B1."""
    coil = {**LIMITS, "max_b1": 25.0}
    capped = {**coil, "design_module_SpatialSelectiveExcitation_max_b1": 0.5}
    design = generated(generate(store, "gre2d", {**GRE, "TE": 30000}, limits=capped))
    seq = pp.io.read(store.directory(design) / "sequence.seq")
    peaks = [
        np.abs(seq.get_block(n).rf.signal).max()
        for n in range(1, seq.num_blocks + 1)
        if seq.get_block(n).rf is not None
    ]
    held = pp.MAX_B1_DERATE * 0.5
    assert max(peaks) / seq.system.gamma * 1e6 <= held * (1 + 1e-6)
    assert seq.definitions["DesignMaxB1"][0] == pytest.approx(pp.MAX_B1_DERATE * 25.0)


def test_every_file_records_the_gradient_amplitude_and_peak_b1_it_was_designed_under(
    store,
):
    limits = {**LIMITS, "design_max_grad": 20.0}
    design = generated(generate(store, "grad_train", {}, limits=limits))
    first = store.directory(design) / "sequence.seq"
    files = [pp.io.read(path) for path in ir.chain(first)]

    held = pp.MAX_GRAD_DERATE * 20.0
    assert len(files) == 2
    for seq in files:
        assert seq.definitions["DesignMaxGrad"][0] == pytest.approx(held)
        assert "DesignMaxB1" not in seq.definitions
    manifest = store.manifest(design)
    assert manifest["design_max_grad_mt_per_m"] == pytest.approx(held)
    assert manifest["design_max_b1_ut"] is None


def test_a_lowered_design_gradient_amplitude_is_one_design_and_holds_every_file(store):
    full = generated(generate(store, "gre2d", GRE))
    limits = {**LIMITS, "design_max_grad": 10.0}
    lowered = generated(generate(store, "gre2d", GRE, limits=limits))
    seq = pp.io.read(store.directory(lowered) / "sequence.seq")

    assert lowered != full
    peak = pp.safety.check_max_grad(seq, pp.Opts(**LIMITS))[1].per_axis.value
    assert peak / seq.system.gamma * 1e3 <= pp.MAX_GRAD_DERATE * 10.0 * (1 + 1e-6)
    assert seq.definitions["DesignMaxGrad"][0] == pytest.approx(9.0)


def test_a_design_in_a_forbidden_band_is_refused(store, monkeypatch):
    # The GRE's lines read under 5 mT/m: a 1 mT/m floor puts them over it.
    monkeypatch.setattr(_checks, "RESONANCE_FLOOR", 1.0)
    limits = {**LIMITS, "forbidden_band_1": "all 1 5000"}
    status, text = generate(store, "gre2d", GRE, limits=limits)
    assert status == 1
    assert "of band 1-5000 Hz" in text


def test_limits_that_cannot_be_read_are_refused(store):
    limits = {**LIMITS, "forbidden_band_1": "w 590 650"}
    for call in ("validate", "generate"):
        inputs = {"plugins": PLUGINS, "plugin": "tiny", "limits": limits}
        inputs["block"] = block({"TE": 8000})
        if call == "generate":
            inputs["store"] = store
        status, text = service.call(call, **inputs)
        assert (status, text.split()[0]) == (1, "ERROR")
        assert "forbidden band" in text


def test_a_design_is_one_of_the_vop_file_contents_its_sar_ratios_came_from(
    tmp_path, store
):
    vops = tmp_path / "vops.npz"
    one = np.ones((1, 1, 1), dtype=complex)
    np.savez(vops, vops=one, global_matrix=one)
    checked = vops.read_bytes()
    limits = {
        **LIMITS,
        "vop_file": str(vops),
        "vop_head_limit": 3.2,
        "vop_local_limit": 10.0,
    }
    first = generated(generate(store, "tiny", {}, limits=limits))
    np.savez(vops, vops=2 * one, global_matrix=one)
    assert generated(generate(store, "tiny", {}, limits=limits)) != first
    vops.write_bytes(checked)
    assert generated(generate(store, "tiny", {}, limits=limits)) == first


def test_a_design_is_converted_under_the_vendor_file_its_limits_name(tmp_path, store):
    vendor = tmp_path / "vendor.txt"
    vendor.write_text(
        "[Grouping]\nboundary_gradient_hz_per_m: 100\nsplit_by_pulses: true\n"
        "split_by_readouts: true\nsplit_navigators: true\n"
        "split_edge_delays: false\n[Grouping End]\n[VendorProfile]\n"
        + "".join(
            f"{name}: float32 0\n"
            for name in (
                "grad_sample",
                "grad_amplitude",
                "rf_sample",
                "rf_amplitude",
                "rf_phase",
                "rf_frequency",
            )
        )
        + "[VendorProfile End]\n"
    )
    limits = {**LIMITS, "ir_vendor_file": str(vendor)}
    first = generated(generate(store, "gre2d", GRE, limits=limits))
    plains = another_scan(store)
    plain = generated(generate(plains, "gre2d", GRE))
    assert first != plain
    cache = store.directory(first) / "sequence.pseg"
    seq = tmp_path / "sequence.seq"
    shutil.copy(plains.directory(plain) / "sequence.seq", seq)
    system = pp.Opts(**LIMITS)
    expected = service.ir.convert(
        seq, system, grouping=service.ir.Grouping(split_edge_delays=False)
    )
    assert cache.read_bytes() == expected.read_bytes()
    vendor.write_text(vendor.read_text().replace("100", "200"))
    assert generated(generate(store, "gre2d", GRE, limits=limits)) != first


def test_an_unreadable_vendor_file_is_refused_and_stores_nothing(tmp_path, store):
    vendor = tmp_path / "vendor.txt"
    vendor.write_text("[Grouping]\n[Grouping End]\n")
    limits = {**LIMITS, "ir_vendor_file": str(vendor)}
    status, reply = generate(store, "tiny", {}, limits=limits)
    assert status == 1
    assert reply.startswith("ERROR ")
    assert list(store) == []


def test_an_imported_chain_is_copied_checked_and_converted(store):
    design = generated(imported(store, FIXTURES / "dedup_gre_pair.seq"))
    directory = store.directory(design)
    assert sorted(p.name for p in directory.iterdir()) == [
        "dedup_gre_pair.seq",
        "dedup_gre_pair_b.seq",
        "manifest.json",
        "sequence.pseg",
        "sequence.seq",
    ]
    assert (directory / "sequence.seq").readlink().as_posix() == "dedup_gre_pair.seq"
    assert store.manifest(design)["plugin"] == ""


def test_importing_the_same_files_at_the_same_prescription_is_one_design(store):
    path = FIXTURES / "dedup_gre_pair.seq"
    first = generated(imported(store, path))
    assert generated(imported(store, path)) == first
    shifted, rotated = another_scan(store, "shifted"), another_scan(store, "rotated")
    moved = generated(imported(shifted, path, (0.0, 0.0, 5.0)))
    quarter = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    turned = generated(imported(rotated, path, rotation=quarter))
    assert len({first, moved, turned}) == 3
    assert shifted.manifest(moved)["fov_offset_mm"] == [0.0, 0.0, 5.0]
    np.testing.assert_allclose(
        np.reshape(rotated.manifest(turned)["fov_rotation"], (3, 3)),
        quarter,
        atol=1e-12,
    )


def test_an_import_under_another_package_version_or_package_file_is_another_design(
    tmp_path, store, monkeypatch
):
    path = FIXTURES / "dedup_gre_pair.seq"
    package = tmp_path / "package"
    package.mkdir()
    module = package / "convert.py"
    module.write_text("SPAN = 1\n")
    monkeypatch.setattr(service, "_designing_packages", lambda: (package,))
    first = generated(imported(store, path))
    assert generated(imported(another_scan(store, "same"), path)) == first
    monkeypatch.setattr(service, "__version__", f"{service.__version__}+other")
    released = generated(imported(another_scan(store, "released"), path))
    module.write_text("SPAN = 2\n")
    edited = generated(imported(another_scan(store), path))
    assert len({first, released, edited}) == 3


def test_an_import_plays_its_main_sequence_as_many_times_as_its_averages(store):
    path = FIXTURES / "dedup_gre_pair.seq"
    averaged = another_scan(store)
    once = generated(imported(store, path))
    twice = generated(imported(averaged, path, averages=2))
    chain = ["dedup_gre_pair.seq", "dedup_gre_pair_b.seq"]

    single = [pp.io.read(store.directory(once) / name) for name in chain]
    double = [pp.io.read(averaged.directory(twice) / name) for name in chain]

    assert twice != once
    assert len(double[0].libraries().block_durations) == len(
        single[0].libraries().block_durations
    )
    assert double[1].duration()[0] == pytest.approx(
        2 * single[1].duration()[0], rel=1e-6
    )
    assert set(double[1].evaluate_labels(evolution="adc")["AVG"]) == {0, 1}


def test_an_import_of_a_fractional_number_of_averages_is_refused(store):
    status, reply = imported(store, FIXTURES / "dedup_gre_pair.seq", averages=1.5)

    assert status == 1
    assert "whole number of averages" in reply
    assert list(store) == []


def test_an_import_beyond_the_scanner_limits_is_refused(store):
    limits = {**FIXTURE_LIMITS, "max_grad": 5.0}
    status, text = imported(store, FIXTURES / "dedup_gre_pair.seq", limits=limits)
    assert status == 1
    assert "gradient amplitude" in text
    assert not any(store.path.iterdir())


def test_a_design_identifier_is_three_integers_a_float32_holds_exactly():
    design = design_id(design_identity("tiny", LIMITS, {"TE": 8000}))
    assert len(design) == 18
    parts = [int(design[start : start + 6], 16) for start in (0, 6, 12)]
    assert all(int(np.float32(part)) == part for part in (*parts, 0xFFFFFF))


def test_a_design_identifier_holding_another_identity_is_refused(store):
    identity = design_identity("tiny", LIMITS, {"TE": 8000})
    staged = store.stage()
    (staged / "sequence.seq").write_bytes(b"designed")
    store.commit(identity, staged, {})
    colliding = identity[:18] + ("0" if identity[18] != "0" else "1") + identity[19:]
    with pytest.raises(ValueError, match="another design with the same identifier"):
        store.find(colliding)


def test_a_design_committed_twice_is_stored_once(store):
    identity = design_identity("tiny", LIMITS, {"TE": 8000})
    stages = [store.stage() for _ in range(2)]
    for stage in stages:
        (stage / "sequence.seq").write_bytes(b"designed")
    designs = [store.commit(identity, stage, {}) for stage in stages]
    assert designs[0] == designs[1] == design_id(identity)
    assert [p.name for p in store.path.iterdir()] == [designs[0]]


def test_a_design_committed_to_a_scan_replaces_the_scans_previous_design(store):
    first = generated(generate(store, "tiny", {"TE": 8000}))
    second = generated(generate(store, "tiny", {"TE": 10000}))
    assert second != first
    assert list(store) == [second]
    assert generated(generate(store, "tiny", {"TE": 10000})) == second


def _stored(store, values):
    identity = design_identity("tiny", LIMITS, values)
    staged = store.stage()
    (staged / "sequence.seq").write_bytes(b"x" * 1000)
    return store.commit(identity, staged, {}), identity


def _aged(scan, seconds, now):
    """Make a scan's directory and everything in it last written ``seconds`` before ``now``."""
    for path in (*scan.path.rglob("*"), scan.path):
        os.utime(path, (now - seconds,) * 2, follow_symlinks=False)


def test_pruning_removes_the_scans_unused_for_longest_first(store):
    old, new = another_scan(store, "old"), another_scan(store, "new")
    _stored(old, {"TE": 8000})
    _stored(new, {"TE": 9000})
    now = time.time()
    _aged(old, 10 * 86400, now)
    assert prune(store.root, max_age=86400, now=now) == ["old"]
    assert scans(store.root) == ["new", "scan"]


def test_a_scan_whose_design_is_found_again_is_used_again(store):
    found, other = another_scan(store, "found"), another_scan(store, "other")
    _, identity = _stored(found, {"TE": 8000})
    _stored(other, {"TE": 9000})
    now = time.time()
    for scan in (found, other, store):
        _aged(scan, 10 * 86400, now)
    assert found.find(identity) is not None
    assert prune(store.root, max_age=86400) == ["other", "scan"]


def test_pruning_to_a_size_keeps_the_most_recently_used(store):
    names = ["first", "second", "third"]
    held = [another_scan(store, name) for name in names]
    for scan, te in zip(held, (8000, 9000, 10000), strict=True):
        _stored(scan, {"TE": te})
    now = time.time()
    _aged(store, 5 * 86400, now)
    for age, scan in zip((4, 3, 2), held, strict=True):
        _aged(scan, age * 86400, now)
    budget = sum(p.stat().st_size for p in held[2].path.rglob("*") if p.is_file())
    assert prune(store.root, max_bytes=budget, now=now) == ["scan", "first", "second"]
    assert scans(store.root) == ["third"]


def test_pruning_removes_a_stage_a_process_left(store):
    stage = store.stage()
    now = time.time()
    os.utime(stage, (now - 7200,) * 2)
    prune(store.root, now=now)
    assert not stage.exists()


def test_pruning_keeps_a_stage_younger_than_an_hour(store):
    """A stage expires by its age, so no reused process id keeps or removes one."""
    stage = store.stage()
    prune(store.root, now=time.time() + 600)
    assert stage.is_dir()


def test_pruning_keeps_a_scan_used_within_the_day_whatever_the_limits(store):
    """A cleaner cannot remove a scan that may still be playing or reconstructing."""
    design, _ = _stored(store, {"TE": 8000})
    assert prune(store.root, max_age=0, max_bytes=0) == []
    assert list(store) == [design]


def test_a_design_being_written_is_invisible_until_it_is_whole(store):
    """A reader on a shared filesystem sees no directory, or the whole design."""
    identity = design_identity("tiny", LIMITS, {"TE": 8000})
    staged = store.stage()
    (staged / "sequence.seq").write_bytes(b"designed")
    assert store.find(identity) is None
    assert list(store) == []
    assert not store.directory(design_id(identity)).exists()
    design = store.commit(identity, staged, {})
    assert store.find(identity) == design


def test_a_stored_design_holds_the_files_its_manifest_records_and_no_other(store):
    design = generated(generate(store, "gre2d", GRE))
    files = {p.name for p in store.directory(design).iterdir()}
    assert files == {"manifest.json", *store.manifest(design)["files"]}


def test_two_processes_designing_one_protocol_at_once_store_it_once(
    tmp_path, limits_file
):
    args = [
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "tiny",
        "--limits",
        str(limits_file),
        "--store",
        str(tmp_path / "designs"),
        "--scan",
        "scan",
    ]
    command = [sys.executable, "-m", "pulserver._cli", "design", "generate", *args]
    running = [
        subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    replies = [p.communicate(block({"TE": 2500})) for p in running]
    assert [p.returncode for p in running] == [0, 0], replies
    assert replies[0][0] == replies[1][0]
    design = replies[0][0].split()[1]
    assert [p.name for p in (tmp_path / "designs" / "scan").iterdir()] == [design]


def _command(*args, stdin=""):
    return subprocess.run(
        [sys.executable, "-m", "pulserver._cli", "design", *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.fixture
def limits_file(tmp_path):
    path = tmp_path / "limits"
    path.write_text(format_limits(LIMITS))
    return path


def test_the_command_replies_on_standard_output_with_its_exit_status(
    tmp_path, limits_file
):
    common = [
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "tiny",
        "--limits",
        str(limits_file),
    ]
    valid = _command("validate", *common, stdin=block({"TE": TEPreset.MINIMUM}))
    assert valid.returncode == 0
    assert valid.stdout.startswith("VALID ")
    store = ["--store", str(tmp_path / "designs")]
    scan = ["--scan", "scan"]
    created = _command("generate", *common, *store, *scan, stdin=block({"TE": 2500}))
    assert created.returncode == 0
    assert created.stdout.startswith("GENERATED ")
    refused = _command("generate", *common, *store, *scan, stdin=block({"TE": 1000}))
    assert refused.returncode == 1
    assert refused.stdout.startswith("ERROR ")
    pruned = _command("prune", *store, "--max-bytes", "0")
    assert (pruned.returncode, pruned.stdout) == (0, "PRUNED 0\n")


def test_a_listing_needs_neither_limits_nor_a_store():
    listed = _command("list", "--plugins", str(PLUGINS), "--plugin", "tiny")
    assert listed.returncode == 0
    header, listing = listed.stdout.split("\n", 1)
    assert header == "PROTOCOL"
    assert parse_listing(listing)["TE"].value == 8000


def test_a_plugin_that_ends_its_process_ends_the_command_without_a_reply(
    limits_file,
):
    crashed = _command(
        "validate",
        "--plugins",
        str(PLUGINS),
        "--plugin",
        "crash",
        "--limits",
        str(limits_file),
        stdin=block({"TE": 8000}),
    )
    assert crashed.returncode != 0
    assert crashed.stdout == ""


def test_the_command_names_an_unknown_plugin(limits_file):
    unknown = _command("list", "--plugins", str(PLUGINS), "--plugin", "absent")
    assert (unknown.returncode, unknown.stdout) == (
        1,
        f"ERROR no plugin 'absent' in {PLUGINS} or among the shipped plugins\n",
    )


def test_the_command_takes_a_plugin_from_the_first_of_its_directories_holding_it(
    tmp_path,
):
    own = tmp_path / "own"
    own.mkdir()
    (own / "gre2d.py").write_text((PLUGINS / "tiny.py").read_text())
    searched = ("--plugins", str(own), "--plugins", str(PLUGINS))

    shadowed = _command("list", *searched, "--plugin", "gre2d")
    shipped = _command("list", *searched, "--plugin", "gre2d_raw")

    assert (
        shadowed.stdout
        == _command("list", "--plugins", str(PLUGINS), "--plugin", "tiny").stdout
    )
    assert (
        shipped.stdout
        == _command("list", "--plugins", str(PLUGINS), "--plugin", "gre2d_raw").stdout
    )
    assert shadowed.returncode == shipped.returncode == 0


def test_the_top_level_command_names_its_commands():
    bare = subprocess.run(
        [sys.executable, "-m", "pulserver._cli"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bare.returncode == 2
    assert "pulserver design" in bare.stderr


@pytest.fixture
def exam(tmp_path):
    """The directory of an exam whose cache holds a B0 map of 3."""
    from pulserver.recon import ExamCache

    directory = tmp_path / "exam"
    ExamCache("exam", directory)["b0_map"] = 3
    return directory


def test_a_hook_taking_exam_reads_the_exam_cache_it_is_given(tmp_path, exam):
    (tmp_path / "exam_reading.py").write_text(EXAM_READING)
    plain = service.call(
        "validate",
        plugins=tmp_path,
        plugin="exam_reading",
        limits=LIMITS,
        block=block({"nx": 4}),
    )
    read = service.call(
        "validate",
        plugins=tmp_path,
        plugin="exam_reading",
        limits=LIMITS,
        block=block({"nx": 4}),
        exam=str(exam),
    )
    assert "no exam" in plain[1]
    assert "b0 3" in read[1]


def test_a_hook_not_taking_exam_is_called_as_without_one(function_plugins, exam):
    plain = validate(function_plugins, "evaluating", {"nx": 20})
    given = service.call(
        "validate",
        plugins=function_plugins,
        plugin="evaluating",
        limits=LIMITS,
        block=block({"nx": 20}),
        exam=str(exam),
    )
    assert given == plain


def test_an_exam_is_part_of_a_design_only_for_a_plugin_reading_it(
    tmp_path, store, exam, function_plugins
):
    from pulserver.recon import ExamCache

    (tmp_path / "exam_reading.py").write_text(EXAM_READING)

    def designed(plugins, plugin, values, exam):
        return generated(
            service.call(
                "generate",
                plugins=plugins,
                plugin=plugin,
                limits=LIMITS,
                block=block(values),
                store=store,
                exam=exam,
            )
        )

    without = designed(tmp_path, "exam_reading", {"nx": 4}, None)
    first = designed(tmp_path, "exam_reading", {"nx": 4}, str(exam))
    assert first != without
    assert designed(tmp_path, "exam_reading", {"nx": 4}, str(exam)) == first
    ExamCache("exam", exam)["b0_map"] = 5
    assert designed(tmp_path, "exam_reading", {"nx": 4}, str(exam)) != first

    ignored = designed(function_plugins, "chained", {"nx": 4}, None)
    assert designed(function_plugins, "chained", {"nx": 4}, str(exam)) == ignored


def _segment_trs(quiet):
    """Five repetitions, each a readout block ``quiet`` s longer than it: a segment per TR."""
    system = pp.Opts(**{k: v for k, v in LIMITS.items() if k != "B0"}, B0=3.0)
    adc = pp.make_adc(num_samples=64, duration=3.2e-3, system=system)
    seq = pp.Sequence(system)
    for _ in range(5):
        seq.add_block(adc, pp.make_delay(3.2e-3 + quiet))
    seq.set_definition("TR", 3.2e-3 + quiet)
    return seq


TIMED = {
    **LIMITS,
    "segment_gap_us": 100,
    "segment_tail_us": 4,
    "segment_min_wait_us": 500,
    "segment_raster_us": 4,
    "segment_adc_tail_us": 20,
    "segment_quiet_margin_us": 4,
}


def test_a_protocol_whose_segments_follow_each_other_without_silence_is_invalid():
    valid = Validation(True, 1.0, "", {})
    refused = service._with_segment_timing(valid, _segment_trs(1e-4), TIMED)

    assert not refused.valid
    assert "segment 0 of subsequence 0 ends at block 1" in refused.info


def test_a_protocol_whose_segments_end_on_enough_silence_stays_valid():
    valid = Validation(True, 1.0, "", {})

    assert service._with_segment_timing(valid, _segment_trs(4e-4), TIMED) == valid


def test_the_shortest_tr_is_lengthened_until_the_waves_stream_in_and_the_design_states_it(
    tmp_path, store
):
    plugins = tmp_path / "streamed"
    plugins.mkdir()
    (plugins / "streamed.py").write_text(STREAMED)

    reply = service.call(
        "generate",
        plugins=[plugins],
        plugin="streamed",
        limits=STREAMING,
        block=block({"TR": TRPreset.MINIMUM}),
        store=store,
    )

    directory = store.directory(generated(reply))
    resolved = (directory / "resolved.protocol").read_text()
    (tr,) = [
        int(line.split(":")[1])
        for line in resolved.splitlines()
        if line.startswith("TR:")
    ]
    assert tr > 2000
    seq = pp.Sequence()
    seq.read(str(directory / "sequence.seq"))
    assert seq.definitions["TR"][0] == pytest.approx(1e-6 * tr)
    manifest = store.manifest(generated(reply))
    assert manifest["scan_time"] == pytest.approx(6e-6 * tr)
    # The validation states the shortest TR its evaluation finds.
    status, validated = validate(
        [plugins], "streamed", {"TR": TRPreset.MINIMUM}, STREAMING
    )
    assert status == 0, validated
    assert "TR: 2000" in validated


def test_a_tr_asked_for_too_short_to_stream_the_waves_in_is_refused_naming_one_that_is_not(
    tmp_path, store
):
    plugins = tmp_path / "streamed"
    plugins.mkdir()
    (plugins / "streamed.py").write_text(STREAMED)

    status, reply = service.call(
        "generate",
        plugins=[plugins],
        plugin="streamed",
        limits=STREAMING,
        block=block({"TR": 2000}),
        store=store,
    )

    assert status != 0
    assert "the waves stream in at a TR of about" in reply
