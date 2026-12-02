"""Whether a plugin's TR may be padded: a longer TR lengthens only the pure delay closing each repetition."""

import pytest
from _host import LIMITS, PLUGINS, value_block

from pulserver import _plugins
from pulserver.design import load_plugin
from pulserver.host import _service as service
from pulserver.host import call
from pulserver.host._limits import design_system
from pulserver.host._padding import pads_tr
from pulserver.protocol import format_tr_padding, parse_tr_padding


def _validate(plugin, values=None, plugins=PLUGINS, **flags):
    status, reply = call(
        "validate",
        plugins=plugins,
        plugin=plugin,
        limits=LIMITS,
        block=value_block(values or {}),
        **flags,
    )
    assert status == 0, reply
    return reply


@pytest.fixture(autouse=True)
def _forget():
    service._PADDINGS.clear()
    yield
    service._PADDINGS.clear()


@pytest.mark.parametrize(
    ("name", "allowed"),
    [("gre2d", True), ("bssfp2d", False), ("epi2d", True), ("epi3d", True)],
)
def test_a_shipped_plugin_pads_its_tr_only_where_a_closing_delay_absorbs_it(
    name, allowed
):
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py")

    assert pads_tr(plugin, design_system(LIMITS)) is allowed


def test_the_padding_block_is_sent_only_when_asked():
    plain = _validate("gre2d", plugins=[_plugins.SEQUENCES])
    asked = _validate("gre2d", plugins=[_plugins.SEQUENCES], tr_padding=True)

    assert "[Padding" not in plain
    assert parse_tr_padding(asked) is True
    assert asked.replace(format_tr_padding(True), "") == plain


def test_the_padding_block_follows_the_layouts_and_precedes_the_display():
    reply = _validate(
        "epi2d",
        {"nx": 32, "ny": 32, "bandwidth": 50e3},
        plugins=[_plugins.SEQUENCES],
        rf_layout=True,
        grad_layout=True,
        tr_padding=True,
    )

    assert reply.index("[GradLayout End]") < reply.index("[Padding]")
    assert reply.index("[Padding End]") < reply.index("[Display]")


def test_a_plugin_without_a_tr_pads_none():
    assert parse_tr_padding(_validate("tiny", tr_padding=True)) is False


def test_an_invalid_reply_carries_no_padding_block():
    status, reply = call(
        "validate",
        plugins=PLUGINS,
        plugin="grad_train",
        limits=LIMITS,
        block=value_block({"TR": 10}),
        tr_padding=True,
    )

    assert status == 0
    assert reply.startswith("INVALID\n")
    assert "[Padding" not in reply


def test_the_padding_of_a_plugin_is_found_once(monkeypatch):
    found = []

    def counted(plugin, system):
        found.append(type(plugin).__name__)
        return True

    monkeypatch.setattr(service, "pads_tr", counted)
    first = _validate("grad_train", {"TR": 2000}, tr_padding=True)
    second = _validate("grad_train", {"TR": 3000}, tr_padding=True)

    assert found == ["GradTrain"]
    assert parse_tr_padding(first) is parse_tr_padding(second) is True


@pytest.mark.parametrize("allowed", [True, False])
def test_the_padding_block_round_trips(allowed):
    assert parse_tr_padding(format_tr_padding(allowed)) is allowed


@pytest.mark.parametrize(
    "text",
    [
        "[Padding]\ntr_padding: allowed\n",
        "[Padding]\ntr_padding: maybe\n[Padding End]\n",
        "[Padding]\n[Padding End]\n",
    ],
)
def test_a_malformed_padding_block_is_refused(text):
    with pytest.raises(ValueError):
        parse_tr_padding(text)


def test_a_reply_without_a_padding_block_reads_as_none():
    assert parse_tr_padding(_validate("gre2d")) is None
