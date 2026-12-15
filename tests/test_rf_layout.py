"""The RF layout an evaluation states, and the blocks that carry it to a scanner."""

import logging
import math
import shutil

import numpy as np
import pypulseqpp as pp
import pytest
from _host import LIMITS, PLUGINS, generate, value_block

from pulserver.design import (
    Evaluation,
    RfLayout,
    SequencePlugin,
    TypeInFloat,
    load_sequence_plugin,
)
from pulserver.host import DesignStore, _service, answer_design_call
from pulserver.protocol import UIParam, UserKey, parse_listing, parse_validation
from pulserver.protocol._wire import (
    format_rf_definitions,
    format_rf_layout,
    parse_rf_definitions,
    parse_rf_layout,
)

SYSTEM = pp.Opts(max_grad=40.0, grad_unit="mT/m", max_slew=150.0, slew_unit="T/m/s")
ENTRIES = {
    UIParam.FLIP: TypeInFloat("flip", default=90.0, unit="deg", range_max=180.0),
    UserKey.USER0: TypeInFloat(
        "refocusing",
        default=150.0,
        unit="deg",
        range_max=180.0,
        description="Refocusing angle",
    ),
}


def _train(refocusing, excitation=90.0, system=SYSTEM):
    """One 1 ms block pulse per flip angle in degrees, an excitation first, 4 ms apart."""
    seq = pp.Sequence(system)
    plays = [(flip, "refocusing") for flip in refocusing]
    if excitation is not None:
        plays.insert(0, (excitation, "excitation"))
    for flip, use in plays:
        seq.add_block(
            pp.make_block_pulse(np.deg2rad(flip), duration=1e-3, system=system, use=use)
        )
        seq.add_block(pp.make_delay(4e-3))
    return seq


def _gre(lines, tr=10e-3):
    """RF-spoiled repetitions of a 1 ms excitation, its phase offset stepping quadratically."""
    seq = pp.Sequence(SYSTEM)
    for line in range(lines):
        phase = np.deg2rad(117.0 * line * (line + 1) / 2)
        seq.add_block(
            pp.make_block_pulse(
                np.deg2rad(15.0),
                duration=1e-3,
                system=SYSTEM,
                phase_offset=phase,
                use="excitation",
            )
        )
        seq.add_block(pp.make_delay(tr - 1e-3))
    return seq


def _pulse(kind, system=SYSTEM):
    """A sinc pulse of 2 ms, a block pulse of 0.5 ms, or a two-channel complex pTx pulse."""
    if kind == "sinc":
        return pp.make_sinc_pulse(
            np.deg2rad(30.0),
            duration=2e-3,
            time_bw_product=4,
            system=system,
            use="excitation",
        )
    if kind == "block":
        return pp.make_block_pulse(
            np.deg2rad(30.0), duration=0.5e-3, system=system, use="excitation"
        )
    t = np.linspace(-1.0, 1.0, 200)
    gauss = np.exp(-4.0 * t**2)
    channels = np.stack([300.0 * gauss + 0j, 200j * gauss * np.exp(3j * t)])
    return pp.make_ptx_pulse(channels, system=system, use="excitation")


def _run_lines(text):
    return [line for line in text.splitlines() if line.startswith("run ")]


def _runs(layout, listed_peak_hz=()):
    return _run_lines(format_rf_layout(layout, listed_peak_hz))


def _echo_app(system, flip=90.0, refocusing=150.0):
    return _train([refocusing] * 2, flip, system)


def _plugin(stated, entries=ENTRIES, change=None):
    """A plugin over :func:`_echo_app` whose evaluation returns ``stated(seq)`` as its layout.

    The evaluated protocol is the request with the values of ``change`` replaced.
    """

    def generate(self, system, protocol):
        return _echo_app(system, **protocol.arguments)

    def evaluate(self, system, protocol):
        seq = _echo_app(system, **protocol.arguments)
        if change is not None:
            protocol = protocol.replace(change)
        return Evaluation(protocol, seq.duration()[0], rf_layout=stated(seq))

    return type(
        "Stated",
        (SequencePlugin,),
        {"generate": generate, "protocol": entries, "evaluate": evaluate},
    )()


STATED_PLUGIN = """\
import pypulseqpp as pp

from pulserver.design import Evaluation, TypeInFloat, RfLayout, SequencePlugin
from pulserver.protocol import UIParam


def app(system, flip=20.0):
    seq = pp.Sequence(system)
    seq.add_block(pp.make_delay(1e-3))
    return seq


class Stated(SequencePlugin):
    protocol = {UIParam.FLIP: TypeInFloat("flip", default=20.0, unit="deg", range_max=180.0)}

    def generate(self, system, protocol):
        return app(system, **protocol.arguments)

    def evaluate(self, system, protocol):
        BODY
"""


def _stated_plugins(tmp_path, body):
    """A directory holding the plugin ``stated``, whose evaluation runs the line ``body``."""
    plugins = tmp_path / "plugins"
    plugins.mkdir(exist_ok=True)
    (plugins / "stated.py").write_text(STATED_PLUGIN.replace("BODY", body))
    return plugins


def _rf_train_variant(tmp_path, stem, old, new):
    """A directory holding ``rf_train`` as the plugin ``stem``, its source with ``old`` replaced by ``new``."""
    source = (PLUGINS / "rf_train.py").read_text()
    assert source.count(old) == 1
    plugins = tmp_path / "plugins"
    plugins.mkdir(exist_ok=True)
    (plugins / f"{stem}.py").write_text(source.replace(old, new))
    return plugins


def _list(rf_definitions=True, plugin="rf_train", plugins=PLUGINS):
    status, reply = answer_design_call(
        "list",
        plugins=plugins,
        plugin=plugin,
        limits=LIMITS,
        rf_definitions=rf_definitions,
    )
    assert status == 0, reply
    return reply


def _validate(values, rf_layout=True, plugin="rf_train", plugins=PLUGINS):
    status, reply = answer_design_call(
        "validate",
        plugins=plugins,
        plugin=plugin,
        limits=LIMITS,
        block=value_block(values),
        rf_layout=rf_layout,
    )
    assert status == 0, reply
    return reply


@pytest.mark.parametrize(
    "stated",
    ["()", "[]", "RfLayout.from_sequence(app(system))"],
    ids=["tuple", "list", "no-rf"],
)
def test_an_empty_layout_sends_no_rf_block(tmp_path, stated):
    plugins = _stated_plugins(
        tmp_path, f"return Evaluation(protocol, 1e-3, rf_layout={stated})"
    )

    listed = _list(plugins=plugins, plugin="stated")
    validated = _validate({}, plugins=plugins, plugin="stated")

    assert listed == _list(False, plugins=plugins, plugin="stated")
    assert validated.startswith("VALID ")
    assert "[RfLayout" not in validated


def test_a_gre_layout_is_one_excitation_and_lists_one_definition_whatever_the_matrix():
    listed = {format_rf_definitions(_gre(lines).rf_instances()) for lines in (1, 8, 16)}

    layout = RfLayout.from_sequence(_gre(1))

    assert len(listed) == 1
    assert _runs(layout) == ["run 0 1 1"]
    assert layout.period == pytest.approx(10e-3)


def test_the_period_defaults_to_the_repetition_and_can_be_stated():
    seq = _train([150.0] * 2)

    assert RfLayout.from_sequence(seq).period == seq.duration()[0]
    assert RfLayout.from_sequence(seq, period=0.25).period == 0.25


@pytest.mark.parametrize("period", [0.0, -1.0, math.nan])
def test_a_period_must_be_positive(period):
    seq = _train([150.0])

    with pytest.raises(ValueError, match="period"):
        RfLayout.from_sequence(seq, period=period)
    with pytest.raises(ValueError, match="period"):
        RfLayout(seq.rf_instances(), period)


def test_a_valid_reply_carries_the_layout_of_the_evaluation():
    reply = _plugin(RfLayout.from_sequence).validate(SYSTEM, {})

    assert reply.valid
    assert reply.rf_layout.instances.definition.tolist() == [0, 1, 1]


@pytest.mark.parametrize("stated", [(), []], ids=["tuple", "list"])
def test_an_evaluation_stating_no_layout_is_valid_and_carries_none(stated):
    reply = _plugin(lambda seq: stated).validate(SYSTEM, {})

    assert reply.valid
    assert reply.rf_layout is None


def test_a_stated_layout_that_is_not_an_rf_layout_is_an_error_of_the_plugin(caplog):
    plugin = _plugin(lambda seq: seq)

    with caplog.at_level(logging.ERROR, logger="pulserver.design"):
        reply = plugin.validate(SYSTEM, {})

    assert (reply.valid, reply.info) == (False, "TypeError in Stated.evaluate")


def test_the_rf_layout_round_trips_the_instance_table_in_order():
    flips = [180.0, 120.0, 120.0, 180.0, 90.0]
    layout = RfLayout.from_sequence(_train(flips))

    read = parse_rf_layout(format_rf_layout(layout))

    assert read.period == pytest.approx(layout.period)
    assert read.definition == tuple(layout.instances.definition.tolist())
    assert read.amplitude == pytest.approx(tuple(layout.instances.amplitude), rel=1e-8)
    assert _runs(layout) == [
        "run 0 1 1",
        "run 1 1 1",
        "run 1 0.666666667 2",
        "run 1 1 1",
        "run 1 0.5 1",
    ]


def test_a_constant_train_is_one_run():
    layout = RfLayout.from_sequence(_train([150.0] * 64))

    assert _runs(layout) == ["run 0 1 1", "run 1 1 64"]
    assert len(parse_rf_layout(format_rf_layout(layout)).definition) == 65


def test_amplitudes_that_print_alike_are_one_run():
    flips = [150.0 * (1.0 + k * 1e-12) for k in range(8)]

    layout = RfLayout.from_sequence(_train(flips))

    assert _runs(layout) == ["run 0 1 1", "run 1 1 8"]


def test_the_rf_layout_carries_no_samples():
    seq = pp.Sequence(SYSTEM)
    for _ in range(4):
        seq.add_block(_pulse("sinc"))
        seq.add_block(pp.make_delay(5e-3))

    layout = RfLayout.from_sequence(seq)

    (definition,) = layout.instances.definitions
    assert definition.waveform.shape == (1, 1000)
    assert format_rf_layout(layout).splitlines() == [
        "[RfLayout]",
        "period 0.028",
        "run 0 1 4",
        "[RfLayout End]",
    ]


def test_the_rf_blocks_are_one_list_per_line_of_nine_significant_digits():
    seq = _train([120.0], excitation=None)
    layout = RfLayout.from_sequence(seq, period=2 / 3)
    bandwidth = f"{pp.calc_rf_bandwidth(seq.get_block(1).rf):.9g}"

    assert format_rf_layout(layout) == (
        "[RfLayout]\nperiod 0.666666667\nrun 0 1 1\n[RfLayout End]\n"
    )
    assert format_rf_definitions(layout.instances) == (
        "[RfDefinitions]\n"
        f"definition 0 refocusing 120 333.333333 {bandwidth} 0 0.0005 0.001 1 2\n"
        "0 0.001\n"
        "1 1\n"
        "0 0\n"
        "[RfDefinitions End]\n"
    )


def test_the_rf_definitions_round_trip_complex_channels():
    seq = pp.Sequence(SYSTEM)
    seq.add_block(_pulse("ptx"))
    layout = RfLayout.from_sequence(seq)
    (written,) = layout.instances.definitions

    (read,) = parse_rf_definitions(format_rf_definitions(layout.instances))

    assert (read.index, read.use) == (0, "excitation")
    assert read.flip_deg == pytest.approx(written.flip_deg, rel=1e-8)
    assert read.peak_hz == pytest.approx(written.peak_hz, rel=1e-8)
    assert (read.delay, read.center) == pytest.approx((written.delay, written.center))
    assert read.waveform.shape == written.waveform.shape == (2, 200)
    assert read.waveform.imag.any()
    np.testing.assert_allclose(read.waveform, written.waveform, rtol=0, atol=1e-8)
    np.testing.assert_allclose(read.time, written.time, rtol=1e-8)


@pytest.mark.parametrize("raster", [1e-6, 2e-6, 10e-6])
@pytest.mark.parametrize("kind", ["sinc", "block", "ptx"])
def test_the_listed_duration_is_the_shape_duration_of_the_event(kind, raster):
    system = pp.Opts(
        max_grad=40.0,
        grad_unit="mT/m",
        max_slew=150.0,
        slew_unit="T/m/s",
        rf_raster_time=raster,
    )
    seq = pp.Sequence(system)
    seq.add_block(_pulse(kind, system))

    (listed,) = parse_rf_definitions(format_rf_definitions(seq.rf_instances()))

    assert listed.duration == pytest.approx(seq.get_block(1).rf.shape_dur, rel=1e-8)


@pytest.mark.parametrize("kind", ["sinc", "block", "ptx"])
def test_the_listed_bandwidth_is_the_one_pypulseqpp_measures_on_the_event(kind):
    seq = pp.Sequence(SYSTEM)
    seq.add_block(_pulse(kind))

    (listed,) = parse_rf_definitions(format_rf_definitions(seq.rf_instances()))

    measured = pp.calc_rf_bandwidth(seq.get_block(1).rf)
    assert listed.bandwidth_hz == pytest.approx(measured, rel=1e-8)


def test_a_definition_played_at_zero_amplitude_lists_no_bandwidth():
    seq = _train([0.0], excitation=None)

    (listed,) = parse_rf_definitions(format_rf_definitions(seq.rf_instances()))

    assert (listed.peak_hz, listed.bandwidth_hz) == (0.0, 0.0)
    assert not listed.waveform.any()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[RfLayout]\nrun 0 1 1\n[RfLayout End]\n", "period"),
        ("[RfLayout]\nperiod 1\nrun 0 1 0\n[RfLayout End]\n", "not a line"),
        ("[RfLayout]\nperiod 1\nrun 0 1\n[RfLayout End]\n", "not a line"),
        ("[RfLayout]\nperiod 1\nrun 0 1 1\n", "not closed"),
    ],
    ids=["no-period", "empty-run", "short-run", "unclosed"],
)
def test_a_malformed_rf_layout_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        parse_rf_layout(text)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda lines: lines[:-1], "not closed"),
        (lambda lines: [*lines[:4], lines[-1]], "cut short"),
        (
            lambda lines: [lines[0], lines[1][:-1] + "3", *lines[2:]],
            "does not hold 3 samples",
        ),
        (lambda lines: [lines[0], "pulse 0", *lines[2:]], "not a definition line"),
    ],
    ids=["unclosed", "cut-short", "wrong-sample-count", "unknown-line"],
)
def test_a_malformed_rf_definition_block_is_refused(edit, message):
    block = format_rf_definitions(_train([150.0], excitation=None).rf_instances())

    with pytest.raises(ValueError, match=message):
        parse_rf_definitions("\n".join(edit(block.splitlines())) + "\n")


def test_the_rf_layout_is_sent_only_when_asked(tmp_path):
    plain = _validate({"etl": 4}, rf_layout=False)
    asked = _validate({"etl": 4})
    refused = _stated_plugins(tmp_path, 'raise ValueError("no design")')
    invalid = _validate({}, plugins=refused, plugin="stated")

    assert "[RfLayout" not in plain
    assert asked.startswith(plain)
    assert asked[len(plain) :] == (
        "[RfLayout]\nperiod 0.023\nrun 0 1 1\nrun 1 1 4\n[RfLayout End]\n"
    )
    assert invalid.startswith("INVALID\n")
    assert "[RfLayout" not in invalid


def test_the_rf_definitions_are_listed_only_when_asked():
    plain = _list(False)
    asked = _list()

    assert "[RfDefinitions" not in plain
    assert asked.startswith(plain)
    excitation, refocusing = parse_rf_definitions(asked)
    assert (excitation.index, excitation.use) == (0, "excitation")
    assert (refocusing.index, refocusing.use) == (1, "refocusing")
    assert (excitation.flip_deg, refocusing.flip_deg) == pytest.approx((90.0, 150.0))
    assert refocusing.peak_hz == pytest.approx(150.0 / 360.0 / 1e-3)


def test_the_rf_definitions_are_evaluated_under_limits():
    status, reply = answer_design_call(
        "list", plugins=PLUGINS, plugin="rf_train", rf_definitions=True
    )

    assert status == 1
    assert reply.startswith("ERROR ")
    assert "limits" in reply


def test_a_listing_whose_default_evaluation_is_invalid_is_replied_without_rf_definitions(
    tmp_path, caplog
):
    plugins = _stated_plugins(tmp_path, 'raise ValueError("no default design")')

    with caplog.at_level(logging.WARNING, logger="pulserver.host"):
        asked = _list(plugins=plugins, plugin="stated")

    assert asked == _list(False, plugins=plugins, plugin="stated")
    warned = [r.getMessage() for r in caplog.records if r.name == "pulserver.host"]
    assert len(warned) == 1
    assert "no default design" in warned[0]


def test_a_reader_ignores_the_blocks_it_does_not_read():
    listed, plain_listing = _list(), _list(False)
    validated, plain_validation = _validate({"etl": 4}), _validate({"etl": 4}, False)
    listing = parse_listing(plain_listing)

    assert parse_listing(listed) == listing
    assert parse_validation(validated, listing) == parse_validation(
        plain_validation, listing
    )
    assert parse_rf_layout(listed) is None
    assert parse_rf_definitions(validated) == []


def test_the_rf_layout_is_the_one_the_evaluation_states():
    read = parse_rf_layout(_validate({"etl": 4}))

    assert read.period == pytest.approx(0.023)
    assert read.definition == (0, 1, 1, 1, 1)
    assert read.amplitude == (1.0,) * 5


@pytest.mark.parametrize(
    "values",
    [
        {"flip": 180.0},
        {"user0_value": 75.0, "etl": 3},
        {"flip": 45.0, "user0_value": 100.0, "etl": 2},
    ],
    ids=["flip-doubled", "refocusing-halved", "both-changed"],
)
def test_a_validated_amplitude_times_the_listed_peak_is_the_peak_the_instance_plays(
    values,
):
    peaks = {record.index: record.peak_hz for record in parse_rf_definitions(_list())}
    own = (
        load_sequence_plugin(PLUGINS / "rf_train.py").validate(SYSTEM, values).rf_layout
    )
    own_peaks = [definition.peak_hz for definition in own.instances.definitions]
    flip, refocusing = values.get("flip", 90.0), values.get("user0_value", 150.0)

    read = parse_rf_layout(_validate(values))

    played = own.instances.amplitude * np.array(own_peaks)[own.instances.definition]
    stated = np.array(read.amplitude) * [peaks[number] for number in read.definition]
    assert stated == pytest.approx(played, rel=2e-9)
    assert read.amplitude == pytest.approx(
        (flip / 90.0, *[refocusing / 150.0] * values.get("etl", 8)), rel=2e-9
    )


def test_a_definition_the_listing_does_not_state_is_validated_as_the_evaluation_states_it(
    tmp_path,
):
    plugins = _rf_train_variant(
        tmp_path, "bare", "default=8, range_min=1", "default=0, range_min=0"
    )

    listed = parse_rf_definitions(_list(plugin="bare", plugins=plugins))
    reply = _validate({"flip": 180.0, "etl": 2}, plugin="bare", plugins=plugins)

    assert [record.index for record in listed] == [0]
    assert _run_lines(reply) == ["run 0 2 1", "run 1 1 2"]


def test_a_validation_whose_default_protocol_is_invalid_states_the_layout_as_evaluated(
    tmp_path, caplog
):
    plugins = _rf_train_variant(
        tmp_path,
        "undesigned",
        "echoes=8):\n",
        'echoes=8):\n    if flip == 90.0:\n        raise ValueError("no design at 90")\n',
    )

    with caplog.at_level(logging.WARNING, logger="pulserver.host"):
        reply = _validate({"flip": 180.0}, plugin="undesigned", plugins=plugins)

    assert parse_rf_layout(reply).amplitude == (1.0,) * 9
    warned = [r.getMessage() for r in caplog.records if r.name == "pulserver.host"]
    assert len(warned) == 1
    assert "default protocol is invalid" in warned[0]


def test_validations_asked_for_their_layout_evaluate_the_default_protocol_once(
    tmp_path, monkeypatch
):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    shutil.copy(PLUGINS / "rf_train.py", plugins / "copied.py")
    requests = []
    validated = _service._validated

    def counting(path, limits, request, exam=None, **lower):
        requests.append(dict(request))
        return validated(path, limits, request, exam, **lower)

    monkeypatch.setattr(_service, "_validated", counting)
    for flip in (60.0, 120.0):
        _validate({"flip": flip}, plugin="copied", plugins=plugins)

    assert len(requests) == 3
    assert requests.count({}) == 1


@pytest.mark.parametrize(
    "listed", [[125.0], [125.0, 0.0]], ids=["not-listed", "listed-as-zero"]
)
def test_an_id_without_a_listed_peak_is_sent_as_the_layout_states_it(listed):
    layout = RfLayout.from_sequence(_train([150.0, 100.0]))

    assert _runs(layout, listed) == [
        "run 0 2 1",
        "run 1 1 1",
        "run 1 0.666666667 1",
    ]


def test_a_layout_over_its_own_peaks_is_sent_as_it_states_it():
    layout = RfLayout.from_sequence(_train([150.0, 100.0, 150.0]))
    own = [definition.peak_hz for definition in layout.instances.definitions]

    assert format_rf_layout(layout, own) == format_rf_layout(layout)


def test_a_train_length_change_keeps_the_definition_ids():
    short, long = (
        RfLayout.from_sequence(_train([150.0] * echoes)) for echoes in (1, 16)
    )

    assert short.instances.definition.tolist() == [0, 1]
    assert long.instances.definition.tolist() == [0] + [1] * 16
    assert format_rf_definitions(short.instances) == format_rf_definitions(
        long.instances
    )


def test_a_flip_schedule_keeps_the_refocusing_id():
    schedule = [180.0, 120.0, 90.0, 90.0, 120.0, 150.0]
    constant = RfLayout.from_sequence(_train([150.0] * 6))
    varied = RfLayout.from_sequence(_train(schedule))

    assert constant.instances.definition.tolist() == [0] + [1] * 6
    assert varied.instances.definition.tolist() == [0] + [1] * 6
    assert varied.instances.amplitude[1:] == pytest.approx(np.array(schedule) / 180.0)
    assert _runs(varied) == [
        "run 0 1 1",
        "run 1 1 1",
        "run 1 0.666666667 1",
        "run 1 0.5 2",
        "run 1 0.666666667 1",
        "run 1 0.833333333 1",
    ]


@pytest.mark.parametrize(
    "values",
    [{}, {"etl": 1}, {"etl": 64}, {"flip": 30, "user0_value": 90, "etl": 3}],
    ids=["default", "one-echo", "longest", "other-angles"],
)
def test_every_layout_row_names_a_listed_definition(values):
    listed = {record.index for record in parse_rf_definitions(_list())}

    layout = parse_rf_layout(_validate(values))

    assert listed == {0, 1}
    assert set(layout.definition) <= listed
    assert len(layout.definition) == 1 + values.get("etl", 8)


def test_a_design_stores_the_sequence_and_its_protocol_only(tmp_path):
    store = DesignStore(tmp_path / "store", "scan")

    design = generate(store, "rf_train", {})

    assert sorted(store.manifest(design)["files"]) == [
        "resolved.protocol",
        "sequence.pseg",
        "sequence.seq",
    ]
