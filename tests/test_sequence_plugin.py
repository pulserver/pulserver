"""The sequence plugin: its hooks, its validation boundary and the design of a request."""

import functools
import logging
import warnings
from pathlib import Path

import pypulseqpp as pp
import pytest

from pulserver import _plugins
from pulserver.design import (
    Evaluation,
    Protocol,
    SequencePlugin,
    TypeInFloat,
    TypeInInt,
    load_sequence_plugin,
)
from pulserver.protocol import UIParam

SYSTEM = pp.Opts(max_grad=40.0, grad_unit="mT/m", max_slew=150.0, slew_unit="T/m/s")
PLUGINS = Path(__file__).parent / "plugins"
ENTRIES = {
    UIParam.TE: TypeInFloat(
        "te",
        default=2.5,
        unit="ms",
        scale=1e-3,
        range_max=80.0,
    ),
    UIParam.NX: TypeInInt("nx", default=3, range_max=100),
}
AVERAGED = ENTRIES | {UIParam.NEX: TypeInInt(range_min=1, range_max=16)}


@pytest.fixture
def calls():
    """The arguments of every call of the app made by :func:`_delays`."""
    return []


def _delays(calls):
    def delays(system, te=2.5e-3, nx=3):
        calls.append({"te": te, "nx": nx})
        return _sequence(system, te, nx)

    return delays


def _sequence(system, duration, count):
    seq = pp.Sequence(system)
    for _ in range(count):
        seq.add_block(pp.make_delay(duration))
    return seq


def _generating(app):
    """A ``generate`` hook calling ``app`` with the arguments of the protocol."""

    def generate(self, system, protocol):
        return app(system, **protocol.arguments)

    return generate


def _plugin(app, **attributes):
    """A plugin generating with ``app``, with the entries of :data:`ENTRIES` and ``attributes``."""
    attributes = {"generate": _generating(app), "protocol": ENTRIES, **attributes}
    return type("Delays", (SequencePlugin,), attributes)()


def _durations(paths):
    return [pp.io.read(path).duration()[0] for path in paths]


def _declared(reply):
    """The wire values of the entries :data:`ENTRIES` declares."""
    return {key: reply.values[key] for key in ENTRIES}


def test_a_listing_states_the_defaults_of_the_entries(calls):
    listing = _plugin(_delays(calls)).listing()

    assert (listing[UIParam.TE].value, listing[UIParam.NX].value) == (2500, 3)
    assert calls == []


def test_a_partial_app_is_called_with_the_limits_and_no_instance_bound(calls, tmp_path):
    plugin = _plugin(functools.partial(_delays(calls), nx=2), protocol={})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        validation, paths = plugin.design(SYSTEM, {}, tmp_path)

    assert validation.valid
    assert calls == [{"te": 2.5e-3, "nx": 2}]
    assert _durations(paths) == [pytest.approx(2 * 2.5e-3)]


def test_a_plugin_without_a_protocol_generates_at_the_defaults_of_its_function(
    calls, tmp_path
):
    plugin = _plugin(_delays(calls), protocol={})

    validation, paths = plugin.design(SYSTEM, {}, tmp_path)

    assert validation.valid
    assert calls == [{"te": 2.5e-3, "nx": 3}]
    assert _durations(paths) == [pytest.approx(3 * 2.5e-3)]


def test_the_default_evaluation_never_generates(calls):
    plugin = _plugin(_delays(calls))

    reply = plugin.validate(SYSTEM, {UIParam.NX: 5})

    assert (reply.valid, reply.duration, reply.info) == (True, None, "")
    assert _declared(reply) == {UIParam.TE: 2500, UIParam.NX: 5}
    assert calls == []


def test_an_evaluation_returning_none_is_the_protocol_unchanged(calls):
    def evaluate(self, system, protocol):
        return None

    reply = _plugin(_delays(calls), evaluate=evaluate).validate(SYSTEM, {UIParam.NX: 5})

    assert (reply.valid, reply.duration, reply.info) == (True, None, "")
    assert _declared(reply) == {UIParam.TE: 2500, UIParam.NX: 5}


def test_a_valid_reply_carries_the_protocol_duration_and_note_of_the_evaluation(calls):
    def evaluate(self, system, protocol):
        achieved = protocol.replace({UIParam.TE: 3e-3})
        return Evaluation(achieved, duration=0.0123, info="TE raised to 3 ms")

    reply = _plugin(_delays(calls), evaluate=evaluate).validate(
        SYSTEM, {UIParam.TE: 2000}
    )

    assert (reply.valid, reply.duration, reply.info) == (
        True,
        0.0123,
        "TE raised to 3 ms",
    )
    assert _declared(reply) == {UIParam.TE: 3000, UIParam.NX: 3}


@pytest.mark.parametrize(
    ("error", "info"),
    [(ValueError("no such design"), "no such design"), (ValueError(), "ValueError")],
)
def test_an_invalid_reply_carries_the_request_and_the_message_of_the_error(
    calls, error, info
):
    def evaluate(self, system, protocol):
        raise error

    reply = _plugin(_delays(calls), evaluate=evaluate).validate(SYSTEM, {UIParam.NX: 7})

    assert (reply.valid, reply.duration, reply.info) == (False, None, info)
    assert _declared(reply) == {UIParam.TE: 2500, UIParam.NX: 7}


def test_a_pypulseq_feasibility_assertion_is_an_expected_rejection(calls, caplog):
    def evaluate(self, system, protocol):
        pp.make_trapezoid("x", system=system, area=1e5, duration=1e-4)

    plugin = _plugin(_delays(calls), evaluate=evaluate)

    with caplog.at_level(logging.WARNING, logger="pulserver.design"):
        reply = plugin.validate(SYSTEM, {})

    assert not reply.valid
    assert "Requested area is too large" in reply.info
    assert [record.levelno for record in caplog.records] == [logging.WARNING]


def test_the_default_generate_is_not_implemented():
    plugin = type("Bare", (SequencePlugin,), {"protocol": {}})()
    protocol = Protocol.from_wire(plugin.protocol, {}, SYSTEM)

    with pytest.raises(NotImplementedError):
        plugin.generate(SYSTEM, protocol)


def test_generate_passes_the_arguments_of_the_protocol_to_the_sequence_function(calls):
    plugin = _plugin(_delays(calls))
    protocol = Protocol.from_wire(
        plugin.protocol, {UIParam.TE: 4000, UIParam.NX: 2}, SYSTEM
    )

    built = plugin.generate(SYSTEM, protocol)

    assert isinstance(built, pp.Sequence)
    assert calls == [{"te": 4e-3, "nx": 2}]


def test_design_writes_one_sequence_as_sequence_seq_in_the_binary_form(calls, tmp_path):
    validation, paths = _plugin(_delays(calls)).design(
        SYSTEM, {UIParam.TE: 4000, UIParam.NX: 2}, tmp_path
    )

    assert validation.valid, validation.info
    assert paths == [str(tmp_path / "sequence.seq")]
    assert b"[BLOCKS]" not in Path(paths[0]).read_bytes()
    assert _durations(paths) == [pytest.approx(2 * 4e-3)]
    assert pp.io.read(paths[0]).get_definition("NextSequence") == ""


def test_design_accepts_the_directory_as_text(calls, tmp_path):
    _, paths = _plugin(_delays(calls)).design(SYSTEM, {}, str(tmp_path))

    assert paths == [str(tmp_path / "sequence.seq")]


def test_design_writes_a_chain_linked_by_next_sequence_in_play_order(tmp_path):
    def chain(system, nx=3):
        return [_sequence(system, 1e-3, 2), _sequence(system, 2e-3, nx)]

    plugin = _plugin(chain, protocol={UIParam.NX: ENTRIES[UIParam.NX]})

    validation, paths = plugin.design(SYSTEM, {UIParam.NX: 4}, tmp_path)

    assert validation.valid, validation.info
    assert [Path(p).name for p in paths] == ["sequence.seq", "sequence_main.seq"]
    assert _durations(paths) == [pytest.approx(2e-3), pytest.approx(4 * 2e-3)]
    prescan, scan = (pp.io.read(path) for path in paths)
    assert prescan.get_definition("NextSequence") == "sequence_main.seq"
    assert scan.get_definition("NextSequence") == ""


def test_design_names_the_files_of_a_longer_chain_by_position(tmp_path):
    def chain(system):
        return [_sequence(system, 1e-3, n) for n in (1, 2, 3, 4)]

    validation, paths = _plugin(chain, protocol={}).design(SYSTEM, {}, tmp_path)

    assert validation.valid, validation.info
    names = [Path(p).name for p in paths]
    assert names == [
        "sequence.seq",
        "sequence_prescan2.seq",
        "sequence_prescan3.seq",
        "sequence_main.seq",
    ]
    linked = [pp.io.read(path).get_definition("NextSequence") for path in paths]
    assert linked == [*names[1:], ""]
    assert _durations(paths) == [pytest.approx(n * 1e-3) for n in (1, 2, 3, 4)]


def test_design_of_an_invalid_request_neither_generates_nor_writes(calls, tmp_path):
    def evaluate(self, system, protocol):
        raise ValueError("no such design")

    plugin = _plugin(_delays(calls), evaluate=evaluate)

    validation, paths = plugin.design(SYSTEM, {}, tmp_path)

    assert (validation.valid, validation.info) == (False, "no such design")
    assert paths == []
    assert calls == []
    assert list(tmp_path.iterdir()) == []


def test_an_error_while_generating_is_not_an_invalid_protocol(tmp_path):
    def failing(system):
        raise RuntimeError("the design failed")

    plugin = _plugin(failing, protocol={})

    assert plugin.validate(SYSTEM, {}).valid
    with pytest.raises(RuntimeError, match="the design failed"):
        plugin.design(SYSTEM, {}, tmp_path)


@pytest.mark.parametrize("returned", [None, "sequence.seq", [], [None]])
def test_a_function_app_returning_neither_a_sequence_nor_a_list_is_a_type_error(
    tmp_path, returned
):
    plugin = _plugin(lambda system: returned, protocol={})

    with pytest.raises(TypeError, match="neither a Sequence nor a list"):
        plugin.design(SYSTEM, {}, tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_a_validation_and_the_design_after_it_call_the_app_once(calls, tmp_path):
    plugin = _plugin(_delays(calls))

    reply = plugin.validate(SYSTEM, {})
    plugin.design(SYSTEM, reply.values, tmp_path)

    assert calls == [{"te": 2.5e-3, "nx": 3}]


def test_a_design_does_not_reuse_the_sequence_of_an_earlier_design(calls, tmp_path):
    plugin = _plugin(_delays(calls))

    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        plugin.design(SYSTEM, {}, tmp_path / name)

    assert len(calls) == 2


def test_an_entry_binding_an_argument_without_a_default_is_refused_at_its_class_statement():
    with pytest.raises(ValueError, match="binds 'nx' and states no default"):

        class Undefaulted(SequencePlugin):
            protocol = {UIParam.NX: TypeInInt("nx", range_max=100)}


@pytest.mark.parametrize(
    "path",
    sorted([*_plugins.SEQUENCES.glob("*.py"), *PLUGINS.glob("*.py")]),
    ids=lambda path: path.stem,
)
def test_a_shipped_or_test_plugin_loads_without_a_deprecation_warning(path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        plugin = load_sequence_plugin(path)

    assert isinstance(plugin, SequencePlugin)


def _prepared(system, nx=3):
    """A delay played once before ``nx`` delays that play on every average."""
    seq = pp.Sequence(system)
    seq.add_block(pp.make_delay(1e-3), pp.make_label("ONCE", "SET", 1))
    seq.add_block(pp.make_delay(2e-3), pp.make_label("ONCE", "SET", 0))
    for _ in range(nx - 1):
        seq.add_block(pp.make_delay(2e-3))
    return seq


def test_a_plugin_lists_averages_only_when_it_declares_them(calls):
    plain = _plugin(_delays(calls)).listing()
    averaged = _plugin(_delays(calls), protocol=AVERAGED).listing()

    assert UIParam.NEX not in plain
    assert averaged[UIParam.NEX].value == 1.0
    assert averaged[UIParam.NEX].editable


def test_a_fractional_number_of_averages_is_refused(calls):
    reply = _plugin(_delays(calls), protocol=AVERAGED).validate(
        SYSTEM, {UIParam.NEX: 1.5}
    )

    assert not reply.valid
    assert "whole number of averages" in reply.info


def test_the_averages_play_the_main_sequence_again_numbered_by_avg(tmp_path):
    plugin = type(
        "Prepared",
        (SequencePlugin,),
        {
            "generate": _generating(_prepared),
            "protocol": {
                UIParam.NX: TypeInInt("nx", default=3, range_max=9),
                UIParam.NEX: TypeInInt(range_min=1, range_max=16),
            },
        },
    )()

    reply, paths = plugin.design(SYSTEM, {UIParam.NEX: 3.0}, tmp_path)

    seq = pp.io.read(paths[-1])
    assert reply.valid
    assert list(seq.libraries().block_durations * 1e3) == pytest.approx(
        [1, 2, 2, 2, 2, 2, 2, 2, 2, 2]
    )
    assert list(seq.evaluate_labels(evolution="blocks")["AVG"]) == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        2,
        2,
        2,
    ]


def _closed(system, nx=3):
    """A delay played once before ``nx`` delays that play on every average, and one once after them."""
    seq = _prepared(system, nx)
    seq.add_block(pp.make_delay(3e-3), pp.make_label("ONCE", "SET", 2))
    return seq


def test_a_once_two_block_plays_once_after_the_last_average(tmp_path):
    plugin = type(
        "Closed",
        (SequencePlugin,),
        {
            "generate": _generating(_closed),
            "protocol": {
                UIParam.NX: TypeInInt("nx", default=3, range_max=9),
                UIParam.NEX: TypeInInt(range_min=1, range_max=16),
            },
        },
    )()

    reply, paths = plugin.design(SYSTEM, {UIParam.NEX: 2.0}, tmp_path)

    seq = pp.io.read(paths[-1])
    assert reply.valid
    assert list(seq.libraries().block_durations * 1e3) == pytest.approx(
        [1, 2, 2, 2, 2, 2, 2, 3]
    )
    assert list(seq.evaluate_labels(evolution="blocks")["AVG"]) == [
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]


def test_one_average_writes_the_main_sequence_as_designed(tmp_path):
    plugin = type(
        "Prepared",
        (SequencePlugin,),
        {
            "generate": _generating(_prepared),
            "protocol": {
                UIParam.NX: TypeInInt("nx", default=3, range_max=9),
                UIParam.NEX: TypeInInt(range_min=1, range_max=16),
            },
        },
    )()

    _, paths = plugin.design(SYSTEM, {}, tmp_path)

    seq = pp.io.read(paths[-1])
    assert list(seq.libraries().block_durations * 1e3) == pytest.approx([1, 2, 2, 2])
    assert "AVG" not in seq.evaluate_labels(evolution="blocks")


def test_the_averages_repeat_the_main_sequence_and_not_its_prescans(tmp_path):
    def chain(system, nx=2):
        return [_sequence(system, 1e-3, 2), _sequence(system, 2e-3, nx)]

    plugin = type(
        "Chained",
        (SequencePlugin,),
        {
            "generate": _generating(chain),
            "protocol": {
                UIParam.NX: TypeInInt("nx", default=2, range_max=9),
                UIParam.NEX: TypeInInt(range_min=1, range_max=16),
            },
        },
    )()

    _, paths = plugin.design(SYSTEM, {UIParam.NEX: 2.0}, tmp_path)

    assert [len(pp.io.read(path).libraries().block_durations) for path in paths] == [
        2,
        4,
    ]


def test_the_scan_time_counts_every_average():
    class Timed(SequencePlugin):
        generate = _generating(_prepared)
        protocol = {
            UIParam.NX: TypeInInt("nx", default=3, range_max=9),
            UIParam.NEX: TypeInInt(range_min=1, range_max=16),
        }

        def evaluate(self, system, protocol):
            return Evaluation(protocol, 1.5)

    assert Timed().validate(SYSTEM, {UIParam.NEX: 4.0}).duration == 6.0
