"""Plugin options: user entries a request states, at which the design calls load the plugin."""

import pytest
from _host import LIMITS, value_block

from pulserver.design import SequencePlugin, TypeInInt, load_sequence_plugin
from pulserver.design._plugin import OptionError
from pulserver.host import DesignStore, _command, _server, _service
from pulserver.protocol import UserKey, parse_listing
from pulserver.protocol._keys import UserNameKey

REPEATED = '''"""Delays, as many as an option says; another option adds a user entry."""

import pypulseqpp as pp
from pypulseqpp import sequences

from pulserver.design import DropdownFloat, Evaluation, SequencePlugin, TypeInFloat, TypeInInt
from pulserver.protocol import UIParam, UserKey

REPETITIONS = (2, 4, 6)
SPACINGS = ("short", "very_long")


def repeated(system, *, te: float = 8e-3, n_extra: int = 0, repetitions=4, spacing="short"):
    seq = pp.Sequence(system)
    delay = te if spacing == "short" else 2 * te
    for _ in range(repetitions + n_extra):
        seq.add_block(pp.make_delay(delay))
    return seq


class Repeated(SequencePlugin):
    app = repeated
    protocol = {
        UIParam.TE: TypeInFloat("te", unit="ms", scale=1e-3, range_min=1.0, range_max=80.0),
        UserKey.USER40: TypeInInt(
            "repetitions", range_max=2, default=1, reload=True, description="Repeats: 0 two, 1 four, 2 six"
        ),
        UserKey.USER41: TypeInInt(
            "spacing", range_max=1, default=0, reload=True, description="Spacing: 0 short, 1 very long"
        ),
        UserKey.USER42: TypeInInt(
            "extra", range_max=1, default=0, reload=True, description="Extra delays: 0 off, 1 on"
        ),
    }

    def protocol_entries(self, options):
        entries = dict(self.protocol)
        if options["extra"]:
            entries[UserKey.USER12] = TypeInInt(
                "n_extra", range_min=0, range_max=8, description="Extra delays"
            )
        return entries

    def evaluate(self, system, protocol):
        sequence = self.generate(system, protocol)
        return Evaluation(protocol, sequences.chain_duration(sequence))

    def generate(self, system, protocol):
        args = protocol.arguments
        args["repetitions"] = REPETITIONS[self.options["repetitions"]]
        args["spacing"] = SPACINGS[self.options["spacing"]]
        return repeated(system, **args)
'''

REPEATS = UserKey.USER40
SPACING = UserKey.USER41
EXTRA = UserKey.USER42


@pytest.fixture
def installed(tmp_path):
    """A scanner layout: ``sequences/sequence3.py`` linked to ``sequences/src/repeated.py``."""
    sequences = tmp_path / "sequences"
    (sequences / "src").mkdir(parents=True)
    (sequences / "src" / "repeated.py").write_text(REPEATED)
    (sequences / "sequence3.py").symlink_to("src/repeated.py")
    return sequences


def _listed(plugins, values=None):
    status, reply = _service.answer_design_call(
        "list",
        plugins=plugins,
        plugin="sequence3",
        block=value_block(values) if values else "",
    )
    assert status == 0, reply
    return parse_listing(reply)


def _generated(store, plugins, options=None):
    status, reply = _service.answer_design_call(
        "generate",
        plugins=plugins,
        plugin="sequence3",
        limits=LIMITS,
        block=value_block({"TE": 5000, **(options or {})}),
        store=store,
    )
    assert status == 0, reply
    return reply.split()[1]


def test_a_plugin_records_every_option_at_the_value_it_was_loaded_with(installed):
    plugin = load_sequence_plugin(installed / "sequence3.py", {"repetitions": 2})

    assert plugin.options == {"repetitions": 2, "spacing": 0, "extra": 0}
    assert load_sequence_plugin(installed / "sequence3.py").options["repetitions"] == 1


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"repetitons": 2}, "declares no option repetitons"),
        ({"repetitions": "two"}, "could not convert"),
        ({"repetitions": 3}, "repetitions is a whole number from 0 to 2"),
        ({"extra": 0.5}, "extra is a whole number from 0 to 1"),
        ({"spacing": -1}, "spacing is a whole number from 0 to 1"),
    ],
)
def test_an_option_the_plugin_does_not_declare_or_take_is_refused(
    installed, options, message
):
    with pytest.raises(OptionError, match=message):
        load_sequence_plugin(installed / "sequence3.py", options)


def test_an_option_is_listed_at_its_user_entry_at_the_value_the_plugin_is_loaded_with(
    installed,
):
    plugin = load_sequence_plugin(installed / "sequence3.py", {"spacing": 1})
    listing = plugin.listing()

    assert listing[REPEATS].value == 1
    assert (listing[REPEATS].range_min, listing[REPEATS].range_max) == (0, 2)
    assert listing[SPACING].value == 1
    assert listing[EXTRA].value == 0
    assert listing[UserNameKey.USER41].value == "Spacing: 0 short, 1 very long"
    assert listing[UserNameKey.USER42].value == "Extra delays: 0 off, 1 on"


def test_an_option_shapes_the_protocol_the_plugin_declares(installed):
    plain = load_sequence_plugin(installed / "sequence3.py")
    extra = load_sequence_plugin(installed / "sequence3.py", {"extra": 1})

    assert UserKey.USER12 not in plain.protocol
    assert UserKey.USER12 in extra.protocol


def test_a_request_for_another_choice_than_the_loaded_one_is_invalid(installed):
    from pulserver.host._limits import design_system

    plugin = load_sequence_plugin(installed / "sequence3.py")

    validation = plugin.validate(design_system(LIMITS), {REPEATS: 2})

    assert not validation.valid
    assert "repetitions 2" in validation.info


def test_a_user_entry_without_a_description_is_refused():
    with pytest.raises(ValueError, match="with a description"):

        class Unnamed(SequencePlugin):
            app = staticmethod(lambda system: None)
            protocol = {UserKey.USER44: TypeInInt("n_extra")}


def test_an_option_that_states_no_default_is_refused():
    with pytest.raises(ValueError, match="stating its default"):

        class Undecided(SequencePlugin):
            app = staticmethod(lambda system: None)
            protocol = {
                UserKey.USER44: TypeInInt(
                    "navigator", reload=True, description="Navigator"
                )
            }


def test_a_listing_is_that_of_the_plugin_at_the_options_of_its_block(installed):
    assert UserKey.USER12 not in _listed(installed)
    assert UserKey.USER12 in _listed(installed, {EXTRA: 1})
    # Other lines, of entries the plugin does or does not list, are not read.
    assert _listed(installed, {EXTRA: 1, "TE": 9000, "user12_value": 3})[
        EXTRA
    ].value == (1)


def test_an_option_entry_that_holds_no_choice_is_an_error_naming_it(installed):
    status, reply = _service.answer_design_call(
        "list", plugins=installed, plugin="sequence3", block=value_block({EXTRA: 2})
    )

    assert status == 1
    assert "user42_value" in reply and "extra" in reply


def test_the_options_of_a_request_are_a_design_of_their_own_and_are_recorded(
    installed, tmp_path
):
    store = DesignStore(tmp_path / "designs", "scan")
    plain = _generated(store, installed)
    six = _generated(store, installed, {REPEATS: 2})

    assert plain != six
    assert store.manifest(six)["options"]["repetitions"] == 2
    assert _generated(store, installed, {REPEATS: 2}) == six
    assert _generated(store, installed, {REPEATS: 1}) == plain


def test_a_request_that_shows_an_entry_its_options_hide_is_refused(installed):
    status, reply = _service.answer_design_call(
        "validate",
        plugins=installed,
        plugin="sequence3",
        limits=LIMITS,
        block=value_block({"TE": 5000, "user12_value": 3}),
    )

    assert status == 1
    assert "user12_value" in reply


def test_a_request_that_shows_an_entry_its_options_add_reaches_the_plugin(installed):
    status, reply = _service.answer_design_call(
        "validate",
        plugins=installed,
        plugin="sequence3",
        limits=LIMITS,
        block=value_block({"TE": 5000, EXTRA: 1, "user12_value": 2}),
    )

    assert status == 0, reply
    assert reply.startswith("VALID 0.03")


def test_the_command_and_the_server_carry_a_listing_s_values(tmp_path, installed):
    values = tmp_path / "values.protocol"
    values.write_text(value_block({EXTRA: 1}))
    args = _command._parser().parse_args(
        [
            "list",
            "--plugins",
            str(installed),
            "--plugin",
            "sequence3",
            "--values",
            str(values),
        ]
    )
    request = _command.request(args, "")

    assert request["input"] == value_block({EXTRA: 1})
    status, reply = _server.answer(request)
    assert status == 0, reply
    assert UserKey.USER12 in parse_listing(reply)


def test_an_option_entry_holds_the_value_the_plugin_is_loaded_with(installed):
    plugin = load_sequence_plugin(installed / "sequence3.py", {"extra": 1})

    assert plugin.protocol[EXTRA].reload
    assert plugin.protocol[EXTRA].default == 1
