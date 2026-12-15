from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest

from pulserver.design import (
    DropdownFloat,
    Evaluation,
    SequencePlugin,
    TypeInFloat,
    load_sequence_plugin,
)
from pulserver.protocol import TEPreset, TRPreset, UIParam
from pulserver.protocol._keys import FloatKey
from pulserver.protocol._prescription import (
    PRESCRIPTION,
    prescribed_offset,
    prescribed_rotation,
)
from pulserver.protocol._schema import InputMode, Kind

PLUGINS = Path(__file__).parent / "plugins"
SHORTEST_TE = 2.5e-3
SYSTEM = pp.Opts(max_grad=40.0, grad_unit="mT/m", max_slew=150.0, slew_unit="T/m/s")

PRESCRIPTIONS = [
    ("tiny", {}),
    ("tiny", {"TE": TEPreset.MINIMUM}),
    ("tiny", {"TE": 12500, "nx": 3}),
    ("gre2d", {}),
    ("gre2d", {"TE": TEPreset.MINIMUM, "TR": TRPreset.MINIMUM}),
    ("gre2d", {"TE": 5000, "TR": 30000, "bandwidth": 130e3}),
    ("gre2d", {"fov": 180.0, "nx": 96}),
]


def stated(system, te: float | None = None, tr: float = 10e-3):
    """Design a delay of ``te``, the shortest where it is ``None``, and record it as the ``TE`` definition."""
    echo = SHORTEST_TE if te is None else te
    seq = pp.Sequence(system)
    seq.set_definition("TE", [echo])
    seq.add_block(pp.make_delay(echo))
    seq.add_block(pp.make_delay(tr))
    return seq


class Stated(SequencePlugin):
    """Evaluates by designing the sequence, and states its ``TE`` definition as the echo time."""

    def generate(self, system, protocol):
        return stated(system, **protocol.arguments)

    def evaluate(self, system, protocol):
        seq = self.generate(system, protocol)
        return Evaluation(protocol.replace({UIParam.TE: seq.definitions["TE"][0]}))


@pytest.fixture(scope="module")
def tiny():
    return load_sequence_plugin(PLUGINS / "tiny.py")


@pytest.fixture(scope="module")
def gre2d():
    return load_sequence_plugin(PLUGINS / "gre2d.py")


def test_a_time_is_listed_in_integer_microseconds(tiny):
    te = tiny.listing()["TE"]
    assert (te.kind, te.value, te.unit, te.mode) == (
        Kind.INT,
        8000,
        "us",
        InputMode.DROPDOWN,
    )
    assert te.options == (TEPreset.MINIMUM,)


def test_a_minimum_request_resolves_to_the_designed_value(tiny, gre2d):
    assert tiny.validate(SYSTEM, {"TE": TEPreset.MINIMUM}).values["TE"] == 2500
    reply = gre2d.validate(SYSTEM, {"TE": TEPreset.MINIMUM})
    assert reply.valid, reply.info
    assert isinstance(reply.values["TE"], int)
    assert 0 < reply.values["TE"] < 8000


def test_an_infeasible_protocol_is_invalid_with_the_design_error_as_info(tiny, gre2d):
    reply = tiny.validate(SYSTEM, {"TE": 1000})
    assert not reply.valid
    assert "shorter than" in reply.info
    assert reply.values["TE"] == 1000
    assert "TR" in gre2d.validate(SYSTEM, {"TR": 1000}).info


class Defaulted(Stated):
    protocol = {
        UIParam.TE: DropdownFloat(
            "te",
            unit="ms",
            scale=1e-3,
            range_max=80.0,
            presets={TEPreset.MINIMUM: None},
            default=4.0,
        ),
        UIParam.TR: TypeInFloat(
            "tr",
            unit="ms",
            scale=1e-3,
            range_max=5000.0,
            default=20.0,
        ),
    }


def test_an_entry_s_default_is_the_protocol_s_initial_value_in_place_of_the_app_s():
    listing = Defaulted().listing()
    values = Defaulted().validate(SYSTEM, {}).values

    assert (listing["TE"].value, listing["TR"].value) == (4000, 20000)
    assert (values["TE"], values["TR"]) == (4000, 20000)


def test_a_time_entry_defaults_to_a_preset_it_offers_and_no_other():
    def bound(**entry):
        entries = {
            UIParam.TE: DropdownFloat(
                "te", default=TEPreset.MINIMUM, **entry, unit="ms", scale=1e-3
            )
        }
        return type("Bound", (Stated,), {"protocol": entries})()

    offered = bound(presets={TEPreset.MINIMUM: None})

    assert offered.listing()["TE"].value == TEPreset.MINIMUM
    assert offered.validate(SYSTEM, {}).values["TE"] == 2500
    with pytest.raises(ValueError, match="does not offer"):
        bound().listing()


def test_a_preset_the_entry_does_not_offer_is_invalid(tiny):
    reply = tiny.validate(SYSTEM, {"TE": TEPreset.IN_PHASE})
    assert not reply.valid
    assert "preset" in reply.info


def test_a_request_for_an_undeclared_entry_is_invalid_and_names_it(tiny):
    reply = tiny.validate(SYSTEM, {"flip": 10.0})
    assert not reply.valid
    assert "flip" in reply.info
    assert "flip" not in reply.values


@pytest.mark.parametrize(("plugin", "prescription"), PRESCRIPTIONS)
def test_resolving_a_resolved_protocol_changes_nothing(plugin, prescription, request):
    sequence = request.getfixturevalue(plugin)
    first = sequence.validate(SYSTEM, prescription)
    assert first.valid, first.info
    assert sequence.validate(SYSTEM, first.values) == first


@pytest.mark.parametrize(("plugin", "prescription"), PRESCRIPTIONS)
def test_a_resolved_protocol_survives_cv_storage(plugin, prescription, request):
    sequence = request.getfixturevalue(plugin)
    first = sequence.validate(SYSTEM, prescription)
    stored = {
        name: float(np.float32(value)) if isinstance(value, float) else value
        for name, value in first.values.items()
    }
    second = sequence.validate(SYSTEM, stored)
    assert second.valid, second.info
    assert {n: np.float32(v) for n, v in second.values.items()} == {
        n: np.float32(v) for n, v in first.values.items()
    }


def test_design_writes_the_resolved_design(tiny, tmp_path):
    validation, paths = tiny.design(SYSTEM, {"TE": TEPreset.MINIMUM}, tmp_path)
    assert validation.values["TE"] == 2500
    assert [Path(p).name for p in paths] == ["sequence.seq"]
    seq = pp.Sequence()
    seq.read(paths[0])
    assert seq.duration()[0] == pytest.approx(4 * 2.5e-3)


def test_nothing_is_written_for_an_invalid_request(tiny, tmp_path):
    validation, paths = tiny.design(SYSTEM, {"TE": 1000}, tmp_path)
    assert not validation.valid
    assert paths == []
    assert list(tmp_path.iterdir()) == []


def test_a_plugin_file_must_define_exactly_one_sequence_plugin(tmp_path):
    empty = tmp_path / "empty.py"
    empty.write_text("VALUE = 1\n")
    with pytest.raises(ValueError, match="defines 0"):
        load_sequence_plugin(empty)


def test_the_listing_ends_with_the_prescription_as_the_identity_and_not_editable(
    tiny,
):
    listing = tiny.listing()
    assert list(listing)[-len(PRESCRIPTION) :] == list(PRESCRIPTION)
    expected = [(0.0, "mm")] * 3 + [(float(v), "") for v in np.eye(3).ravel()]
    for name, (value, unit) in zip(PRESCRIPTION, expected, strict=True):
        entry = listing[name]
        assert (entry.kind, entry.value, entry.mode, entry.unit) == (
            Kind.FLOAT,
            value,
            InputMode.OFF,
            unit,
        )


def test_the_prescription_travels_through_resolution_unchanged(gre2d):
    quarter = {"fov_rotation_11": 0.0, "fov_rotation_12": -1.0}
    quarter |= {"fov_rotation_21": 1.0, "fov_rotation_22": 0.0}
    request = {"nx": 32, "ny": 32, "fov_offset_x": 12.5, "fov_offset_z": -4.0}
    values = gre2d.validate(SYSTEM, {**request, **quarter}).values
    assert prescribed_offset(values) == pytest.approx((0.0125, 0.0, -0.004))
    np.testing.assert_allclose(
        prescribed_rotation(values), [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
    )


def test_a_request_whose_rotation_is_not_orthonormal_is_invalid(tiny):
    reply = tiny.validate(SYSTEM, {"fov_rotation_33": 1.01})
    assert not reply.valid
    assert "not orthonormal" in reply.info


def test_a_sequence_plugin_may_not_bind_a_prescription_entry(tiny):
    with pytest.raises(ValueError, match="prescription entries"):
        type(
            "Moved",
            (SequencePlugin,),
            {"protocol": {FloatKey.FOV_OFFSET_X: TypeInFloat("te")}},
        )


def test_a_sequence_without_protocol_plays_its_functions_defaults():
    class Bare(SequencePlugin):
        def generate(self, system, protocol):
            return stated(system)

    assert set(Bare().listing()) == set(PRESCRIPTION)
    assert Bare().validate(SYSTEM, {}).valid


def test_an_entry_the_interpreter_does_not_know_is_refused_with_the_names_it_resembles():
    with pytest.raises(ValueError, match=r"did you mean \['TE'"):

        class Lowercase(SequencePlugin):
            protocol = {"te": TypeInFloat("te", default=8.0, unit="ms", scale=1e-3)}
