"""The gradient layout an evaluation states, the block that carries it to a scanner, and the periods a scanner asks back."""

import json
import logging

import numpy as np
import pypulseqpp as pp
import pytest
from _host import LIMITS, PLUGINS, value_block

from pulserver import _plugins, ir
from pulserver._zoo._evaluation import count_excitations
from pulserver.design import (
    Evaluation,
    GradLayout,
    GradRepetition,
    GradShape,
    Protocol,
    SequencePlugin,
    TimeParam,
    design_period,
    load_plugin,
)
from pulserver.host import DesignStore, call
from pulserver.host._limits import design_periods, design_system, split_limits
from pulserver.mrd._sequence import read_chain
from pulserver.protocol import (
    FloatKey,
    TRPreset,
    UIParam,
    format_grad_layout,
    parse_grad_layout,
)

SYSTEM = pp.Opts(
    max_grad=40.0, grad_unit="mT/m", max_slew=150.0, slew_unit="T/m/s", B0=3.0
)
PERIOD_US = 4000
ASKED = {**LIMITS, "design_period_calibration_us": PERIOD_US}


def _validate(values=None, limits=LIMITS, plugin="grad_train", **flags):
    status, reply = call(
        "validate",
        plugins=PLUGINS,
        plugin=plugin,
        limits=limits,
        block=value_block(values or {}),
        **flags,
    )
    assert status == 0, reply
    return reply


def _shape(times_us, gradient, duration_us):
    return GradShape(
        1e-6 * np.asarray(times_us, dtype=float),
        np.asarray(gradient, dtype=float),
        1e-6 * duration_us,
    )


TRAPEZOID = _shape(
    [0, 200, 1200, 1400], [[0, 0, 0], [2e5, 0, 0], [2e5, 0, 0], [0, 0, 0]], 1500
)


def test_a_plugin_stating_no_gradient_layout_replies_as_without_the_flag():
    for plugin in ("rf_train", "gre2d", "tiny"):
        plain = _validate(plugin=plugin)
        asked = _validate(plugin=plugin, grad_layout=True)

        assert asked == plain
        assert "[GradLayout" not in asked


def test_the_gradient_layout_is_sent_only_when_asked():
    plain = _validate()
    asked = _validate(grad_layout=True)
    invalid = _validate({"TR": 10}, grad_layout=True)

    assert "[GradLayout" not in plain
    assert asked.startswith(plain)
    assert asked[len(plain) :].startswith("[GradLayout]\n")
    assert asked.endswith("[GradLayout End]\n")
    assert invalid.startswith("INVALID\n")
    assert "[GradLayout" not in invalid


def test_the_gradient_block_follows_the_rf_block_and_precedes_the_display_block():
    status, reply = call(
        "validate",
        plugins=[_plugins.SEQUENCES],
        plugin="epi2d",
        limits=LIMITS,
        block=value_block({"nx": 32, "ny": 32, "bandwidth": 50e3}),
        rf_layout=True,
        grad_layout=True,
    )

    assert status == 0, reply
    assert reply.index("[RfLayout End]") < reply.index("[GradLayout]")
    assert reply.index("[GradLayout End]") < reply.index("[Display]")


def test_the_gradient_layout_round_trips_its_corner_points_copies_and_periods():
    layout = GradLayout(
        (
            GradRepetition("main", TRAPEZOID, 4e-3, 2, FloatKey.TR),
            GradRepetition("calibration", TRAPEZOID, 9e-3, 1),
        )
    )

    record = parse_grad_layout(format_grad_layout(layout))

    assert len(record.shapes) == 1
    main, calibration = record.repetitions
    assert (main.name, main.control, main.period_us, main.copies) == (
        "main",
        UIParam.TR,
        4000.0,
        2,
    )
    assert (calibration.name, calibration.control, calibration.period_us) == (
        "calibration",
        None,
        9000.0,
    )
    time, gradient = record.corner_points(0)
    assert time.tolist() == [0, 200, 1200, 1400, 1500, 1700, 2700, 2900, 3000, 4000]
    assert gradient[:, 0].tolist() == pytest.approx(
        [0, 2e5, 2e5, 0, 0, 2e5, 2e5, 0, 0, 0]
    )
    assert not gradient[:, 1:].any()
    time, gradient = record.corner_points(1, period_us=12000)
    assert time[-1] == 12000
    assert gradient[-1].tolist() == [0, 0, 0]


def test_a_scanner_costs_one_group_of_copies_over_its_share_of_the_period():
    layout = GradLayout(
        (GradRepetition("main", TRAPEZOID, 12e-3, 2, FloatKey.TR, groups=3),)
    )

    record = parse_grad_layout(format_grad_layout(layout))

    (main,) = record.repetitions
    assert (main.copies, main.groups, main.period_us) == (2, 3, 12000.0)
    time, gradient = record.corner_points(0)
    assert time[-1] == pytest.approx(4000.0)
    assert np.count_nonzero(gradient[:, 0]) == 4
    with pytest.raises(ValueError, match="3 groups of 2 copies"):
        GradRepetition("main", TRAPEZOID, 8e-3, 2, FloatKey.TR, groups=3)


def test_scaled_copies_of_one_repetition_share_its_shape():
    weaker = _shape(
        1e6 * TRAPEZOID.time, 0.25 * TRAPEZOID.gradient, 1e6 * TRAPEZOID.duration
    )
    layout = GradLayout(
        (
            GradRepetition("main", TRAPEZOID, 2e-3, 1, FloatKey.TR),
            GradRepetition("calibration", weaker, 2e-3, 1),
        )
    )

    record = parse_grad_layout(format_grad_layout(layout))

    assert len(record.shapes) == 1
    amplitudes = [r.amplitude_hz_per_m for r in record.repetitions]
    assert amplitudes == pytest.approx([2e5, 5e4])
    assert np.abs(record.shapes[0].gradient).max() == 1.0


def test_a_repetition_playing_no_gradient_is_sent_at_zero_amplitude():
    silent = _shape([0, 1000], [[0, 0, 0], [0, 0, 0]], 1000)
    layout = GradLayout((GradRepetition("main", silent, 1e-3, 1, FloatKey.TR),))

    record = parse_grad_layout(format_grad_layout(layout))

    assert record.repetitions[0].amplitude_hz_per_m == 0.0
    assert not record.shapes[0].gradient.any()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[GradLayout]\nshape 0 2 10\n0 10\n0 0\n0 0\n", "not closed"),
        (
            "[GradLayout]\nshape 0 2 10\n0 10\n0 0\n0\n0 0\n[GradLayout End]\n",
            "corners",
        ),
        ("[GradLayout]\nrepetition main TR 10 0 1 1\n[GradLayout End]\n", "not a line"),
        ("[GradLayout]\nperiod 10\n[GradLayout End]\n", "not a line"),
    ],
)
def test_a_malformed_gradient_layout_is_refused(text, message):
    with pytest.raises(ValueError, match=message):
        parse_grad_layout(text)


def test_a_reply_without_a_gradient_block_reads_as_none():
    assert parse_grad_layout(_validate()) is None


@pytest.mark.parametrize(
    ("repetition", "error"),
    [
        (lambda: GradRepetition("two words", TRAPEZOID, 2e-3, 1), ValueError),
        (lambda: GradRepetition("main", TRAPEZOID, 2e-3, 0), ValueError),
        (lambda: GradRepetition("main", TRAPEZOID, 2e-3, 1, groups=0), ValueError),
        (lambda: GradRepetition("main", TRAPEZOID, 2e-3, 2), ValueError),
        (lambda: GradRepetition("main", TRAPEZOID, 2e-3, 1, UIParam.TE), TypeError),
        (
            lambda: GradLayout((GradRepetition("a", TRAPEZOID, 2e-3, 1),) * 2),
            ValueError,
        ),
        (lambda: _shape([0, 10], [[0, 0, 0]], 10), ValueError),
        (lambda: _shape([10, 0], [[0, 0, 0]] * 2, 10), ValueError),
        (lambda: _shape([0, 20], [[0, 0, 0]] * 2, 10), ValueError),
    ],
)
def test_an_inconsistent_layout_is_refused(repetition, error):
    with pytest.raises(error):
        repetition()


class _Stated(SequencePlugin):
    """A plugin whose evaluation states the layout its class attribute holds."""

    app = staticmethod(lambda system, tr=None: pp.Sequence(system))
    protocol = {
        UIParam.TR: TimeParam(
            "tr", range_min=1000, range_max=100000, presets={TRPreset.MINIMUM: None}
        )
    }
    stated = ()

    def evaluate(self, system, protocol):
        return Evaluation(
            protocol.replace({UIParam.TR: 2e-3}), 1.0, grad_layout=self.stated
        )


@pytest.mark.parametrize(
    ("stated", "message"),
    [
        (
            GradLayout((GradRepetition("main", TRAPEZOID, 3e-3, 1, FloatKey.TR),)),
            "not the evaluated",
        ),
        ("layout", "GradLayout"),
    ],
)
def test_a_period_that_is_not_the_evaluated_tr_is_invalid(stated, message, caplog):
    _Stated.stated = stated
    with caplog.at_level(logging.ERROR, logger="pulserver.design"):
        validation = _Stated().validate(SYSTEM, {})

    assert not validation.valid
    assert message in validation.info or message in caplog.text


def test_a_period_following_the_tr_needs_the_tr_entry():
    class Untimed(_Stated):
        protocol = {}

        def evaluate(self, system, protocol):
            return Evaluation(protocol, 1.0, grad_layout=self.stated)

    Untimed.stated = GradLayout(
        (GradRepetition("main", TRAPEZOID, 2e-3, 1, FloatKey.TR),)
    )

    validation = Untimed().validate(SYSTEM, {})

    assert not validation.valid
    assert "not an entry of the protocol" in validation.info


def test_a_design_period_is_a_positive_limit_in_microseconds():
    assert design_periods(ASKED) == {"calibration": pytest.approx(4e-3)}
    assert design_period(design_system(ASKED), "calibration") == pytest.approx(4e-3)
    assert design_period(design_system(LIMITS), "calibration") is None
    assert not hasattr(design_system(LIMITS), "design_periods")
    with pytest.raises(ValueError, match="positive"):
        split_limits({**LIMITS, "design_period_calibration_us": 0})
    with pytest.raises(ValueError, match="not design limits"):
        split_limits({**LIMITS, "design_period_us": 1000})


def test_a_period_asked_lengthens_the_calibration_the_layout_states():
    native = parse_grad_layout(_validate(grad_layout=True))
    asked = parse_grad_layout(_validate(limits=ASKED, grad_layout=True))

    assert [r.name for r in asked.repetitions] == ["main", "calibration"]
    assert native.repetitions[0] == asked.repetitions[0]
    assert native.repetitions[1].period_us == pytest.approx(1500)
    assert asked.repetitions[1].period_us == pytest.approx(PERIOD_US)
    # The calibration is stated at its shortest, so a scanner searches its
    # least period afresh at every validation.
    assert asked.shapes[asked.repetitions[1].shape].duration_us == pytest.approx(1500)


def test_a_period_asked_is_designed_and_recorded_in_every_file(tmp_path):
    store = DesignStore(tmp_path / "store", "scan")

    def generated(limits):
        status, reply = call(
            "generate",
            plugins=PLUGINS,
            plugin="grad_train",
            limits=limits,
            block=value_block({}),
            store=store,
        )
        assert status == 0, reply
        directory = store.directory(reply.split()[1])
        return [seq for _, seq in read_chain(directory / "sequence.seq")]

    native, asked = generated(LIMITS), generated(ASKED)

    assert all("DesignPeriodCalibration" not in seq.definitions for seq in native)
    for seq in asked:
        assert seq.definitions["DesignPeriodCalibration"][0] == pytest.approx(4e-3)
    assert native[0].definitions["TR"][0] == pytest.approx(1.5e-3)
    assert asked[0].definitions["TR"][0] == pytest.approx(4e-3)
    assert asked[1].duration()[0] == native[1].duration()[0]


def test_a_period_no_repetition_is_named_by_changes_no_reply():
    replies = [
        _validate(limits=limits, grad_layout=True)
        for limits in (LIMITS, {**LIMITS, "design_period_other_us": 9000})
    ]

    assert replies[0] == replies[1]


def _bytes(seq, path):
    seq.write(str(path))
    return path.read_bytes()


@pytest.mark.parametrize("name", ["epi2d", "epi3d"])
def test_an_epi_plugin_designs_its_calibration_at_the_period_asked_and_no_other_file(
    name, tmp_path
):
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py")
    small = {"n_x": 32, "n_y": 32, "readout_bandwidth_hz": 50e3}
    if name == "epi3d":
        small |= {"n_z": 8}
    native = plugin.app(design_system(LIMITS), **small)
    asked = plugin.app(
        design_system({**LIMITS, "design_period_calibration_us": 60000}), **small
    )
    unwrapped = plugin.app.__wrapped__(design_system(LIMITS), **small)

    for before, after, plain in zip(native, asked, unwrapped, strict=True):
        written = _bytes(before, tmp_path / "before.seq")
        assert written == _bytes(plain, tmp_path / "plain.seq")
        if before.definitions["Name"].endswith("_calibration"):
            shots = count_excitations(after)
            assert shots == count_excitations(before)
            assert after.duration()[0] == pytest.approx(shots * 60e-3)
        else:
            assert _bytes(after, tmp_path / "after.seq") == written


@pytest.mark.parametrize("name", ["epi2d", "epi3d"])
def test_an_epi_layout_states_its_shots_over_the_tr_and_its_calibration_over_its_period(
    name,
):
    values = {"nx": 32, "ny": 32, "bandwidth": 50e3}
    if name == "epi3d":
        values["nslices"] = 8
    status, reply = call(
        "validate",
        plugins=[_plugins.SEQUENCES],
        plugin=name,
        limits=ASKED | {"design_period_calibration_us": 60000},
        block=value_block(values),
        grad_layout=True,
    )
    assert status == 0, reply
    record = parse_grad_layout(reply)
    tr = float(reply.split("TR: ")[1].split()[0])

    stated = {repetition.name: repetition for repetition in record.repetitions}
    assert set(stated) == {"main", "calibration", "field_pair"}
    main, calibration = stated["main"], stated["calibration"]
    assert (main.control, main.period_us) == (UIParam.TR, tr)
    shot = record.shapes[main.shape].duration_us
    assert main.groups * main.copies * shot <= main.period_us + 1e-3
    assert calibration.control is None
    assert calibration.period_us == pytest.approx(60000)
    assert record.shapes[calibration.shape].duration_us < 60000
    assert stated["field_pair"].control is None


def _converted_chain(chain, directory, limits):
    """Write a chain as the design calls do and convert it under ``limits``."""
    paths = [directory / f"file{index}.seq" for index in range(len(chain))]
    for index, seq in enumerate(chain):
        if index + 1 < len(chain):
            seq.set_definition(key="NextSequence", value=paths[index + 1].name)
        seq.write(str(paths[index]))
    ir.convert(paths[0], split_limits(limits)[0])
    return paths[0]


def _energy(time_us, gradient):
    a, b = gradient[:-1], gradient[1:]
    return float(
        np.sum(1e-6 * np.diff(time_us) * np.sum(a * a + a * b + b * b, axis=1)) / 3
    )


@pytest.mark.parametrize("name", ["epi2d", "epi3d"])
@pytest.mark.parametrize(
    "periods",
    [{}, {"design_period_calibration_us": 60000, "design_period_field_pair_us": 4e6}],
    ids=["shortest", "asked"],
)
def test_an_epi_layout_states_the_repetitions_the_stored_design_is_costed_on(
    name, periods, tmp_path
):
    """Each stated repetition plays the energy of both stretches of its file, and its corners."""
    limits = LIMITS | periods
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py")
    values = {key: p.value for key, p in plugin.listing().items() if p.editable}
    # 64 lines: the calibration's region leaves line 0 out, so each of its
    # shots is one repetition.
    values |= {"nx": 32, "ny": 64, "bandwidth": 50e3}
    if name == "epi3d":
        values["nslices"] = 8
    system = design_system(limits)
    validation = plugin.validate(system, values)
    chain = plugin.generate(
        system, Protocol.from_wire(plugin.protocol, validation.values, system)
    )
    first = _converted_chain(chain, tmp_path, limits)
    stem = chain[-1].definitions["Name"]
    files = {seq.definitions["Name"]: index for index, seq in enumerate(chain)}
    stated = {
        "main": files[stem],
        "calibration": files[f"{stem}_calibration"],
        "field_pair": files[f"{stem}_field_forward"],
    }

    for repetition in validation.grad_layout.repetitions:
        index = stated[repetition.name]
        shape = repetition.shape
        energy = _energy(1e6 * shape.time, shape.gradient)
        for kind in ("heaviest", "heaviest_repetition"):
            stretch = ir.gradient_stretch(first, index, kind)
            costed = _energy(stretch["time_us"], stretch["gradient_hz_per_m"])
            assert energy == pytest.approx(costed, rel=1e-3), (repetition.name, kind)
            assert abs(shape.time.size - len(stretch["time_us"])) <= 1
        if periods and repetition.control is None:
            asked = periods[f"design_period_{repetition.name}_us"]
            assert 1e6 * repetition.period == pytest.approx(asked, abs=10.0)


#: The shipped plugins whose evaluation states a gradient layout.
STATING = {
    "bssfp3d",
    "epi2d",
    "epi3d",
    "gre2d",
    "gre3d",
    "gre_multiecho2d",
    "gre_multiecho3d",
    "gre_propeller2d",
    "gre_radial2d",
    "gre_spiral2d",
    "gre_stack_of_blades3d",
    "gre_stack_of_spirals3d",
    "gre_stack_of_stars3d",
    "se2d",
    "se3d",
    "se_propeller2d",
    "se_radial2d",
    "se_spiral2d",
    "se_stack_of_blades3d",
    "se_stack_of_spirals3d",
    "se_stack_of_stars3d",
}
SHIPPED = sorted(path.stem for path in _plugins.SEQUENCES.glob("*.py"))


@pytest.mark.parametrize("name", SHIPPED)
def test_a_shipped_plugin_states_its_heaviest_repetition_over_its_tr_where_it_can(
    name,
):
    plugin = load_plugin(_plugins.SEQUENCES / f"{name}.py")
    request = {key: p.value for key, p in plugin.listing().items() if p.editable}

    validation = plugin.validate(design_system(LIMITS), request)

    assert validation.valid, validation.info
    if name not in STATING:
        assert validation.grad_layout is None
        return
    main = validation.grad_layout.repetitions[0]
    assert (main.name, main.control) == ("main", UIParam.TR)
    assert main.period == pytest.approx(1e-6 * validation.values[UIParam.TR])
    assert main.groups * main.copies * main.shape.duration <= main.period * (1 + 1e-9)
    assert main.shape.peak > 0


#: Limits of a 3 T system with a nerve model the shipped 3D EPI exceeds at
#: the design slew rate, so generate lowers it.
NERVE = {
    "B0": 3.0,
    "max_grad": 50.0,
    "grad_unit": "mT/m",
    "max_slew": 200.0,
    "slew_unit": "T/m/s",
    "rf_raster_time": 2e-6,
    "grad_raster_time": 4e-6,
    "adc_raster_time": 2e-6,
    "block_duration_raster": 4e-6,
    "pns_chronaxie": 360e-6,
    "pns_rheobase": 57.5,
    "pns_limit": 0.78,
}


@pytest.mark.parametrize("values", [{}, {"nx": 64}], ids=["defaults", "edited"])
def test_a_3d_epi_validated_after_generate_lowered_its_slew_rate_states_the_shots_it_plays(
    values, tmp_path
):
    """The evaluation states no representative sequence: it is made at the slew rate generate lowered the request to."""
    block = value_block(values)
    store = DesignStore(tmp_path / "store", "scan")
    plugins = [_plugins.SEQUENCES]

    status, generated = call(
        "generate",
        plugins=plugins,
        plugin="epi3d",
        limits=NERVE,
        block=block,
        store=store,
    )
    assert status == 0, generated
    status, reply = call(
        "validate",
        plugins=plugins,
        plugin="epi3d",
        limits=NERVE,
        block=block,
        grad_layout=True,
    )
    assert status == 0, reply

    directory = store.directory(generated.split()[1])
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["design_max_slew_t_per_m_per_s"] < 150.0
    record = parse_grad_layout(reply)
    first = directory / "sequence.seq"
    files = {"calibration": 0, "field_pair": 1, "main": len(ir.chain(first)) - 1}
    for repetition in record.repetitions:
        stretch = ir.gradient_stretch(
            first, files[repetition.name], "heaviest_repetition"
        )
        shape = record.shapes[repetition.shape]
        stated = _energy(shape.time_us, shape.gradient * repetition.amplitude_hz_per_m)
        played = _energy(stretch["time_us"], stretch["gradient_hz_per_m"])
        assert stated == pytest.approx(played, rel=1e-3), repetition.name
        assert abs(len(shape.time_us) - len(stretch["time_us"])) <= 1, repetition.name


@pytest.mark.parametrize("scale", [1.0, 2.1])
def test_a_3d_epi_states_every_repetition_at_the_periods_it_is_asked(scale):
    """The TR and the field pair's period raised alike, as a scanner raises them, leave every repetition in the layout."""
    plugin = load_plugin(_plugins.SEQUENCES / "epi3d.py")
    values = {key: p.value for key, p in plugin.listing().items() if p.editable}
    shortest = plugin.validate(design_system(LIMITS), values)
    tr = round(scale * shortest.values[UIParam.TR])
    limits = LIMITS | {
        "design_period_field_pair_us": tr,
        "design_period_calibration_us": 60000,
    }

    asked = plugin.validate(design_system(limits), values | {UIParam.TR: tr})

    names = [repetition.name for repetition in asked.grad_layout.repetitions]
    assert names == [r.name for r in shortest.grad_layout.repetitions]
    assert set(names) == {"main", "field_pair", "calibration"}
