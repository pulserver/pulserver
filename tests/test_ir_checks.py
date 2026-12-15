"""The checks a chain passes before its IR is built, and its SAR against a reference."""

import json
import re

import numpy as np
import pypulseqpp as pp
import pytest
from pypulseqpp import safety

from pulserver import ir
from pulserver.ir._checks import SarRatio, SplLevels, sar_ratios, spl_levels

SYSTEM = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
#: A quarter turn about z: logical x plays on physical y.
QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
EIGHTH = np.array(
    [[np.sqrt(0.5), -np.sqrt(0.5), 0.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0], [0, 0, 1]]
)
BAND_X = safety.ForbiddenBand("x", 900.0, 1100.0, 5.0)
BAND_Y = safety.ForbiddenBand("y", 900.0, 1100.0, 5.0)


def _written(tmp_path, blocks):
    seq = pp.Sequence(SYSTEM)
    for events in blocks:
        seq.add_block(*events)
    path = tmp_path / "sequence.seq"
    seq.write(path)
    return path


def _mT(axis, amplitude, rise_time, flat_time=1e-3):
    return pp.make_trapezoid(
        axis,
        amplitude=amplitude * 1e-3 * SYSTEM.gamma,
        rise_time=rise_time,
        flat_time=flat_time,
        system=SYSTEM,
    )


@pytest.fixture
def diagonal(tmp_path):
    """32 mT/m on x and y at once, at 100 T/m/s: sqrt(2) of that on one axis at 45 degrees."""
    return _written(tmp_path, [(_mT("x", 32, 320e-6), _mT("y", 32, 320e-6))])


@pytest.fixture
def train(tmp_path):
    """60 ms of 15 mT/m lobes alternating on x every 0.5 ms: 1 kHz."""
    lobes = [(_mT("x", sign * 15, 100e-6, 300e-6),) for sign in (1, -1)]
    return _written(tmp_path, lobes * 60)


def test_a_gradient_within_the_limit_on_each_logical_axis_can_exceed_it_on_a_physical_one(
    diagonal,
):
    assert ir.check_limits(diagonal, SYSTEM) == []
    assert ir.check_limits(diagonal, SYSTEM, rotation=EIGHTH) == [
        "gradient amplitude of 45.3 mT/m on y in block 1 exceeds 40.0 mT/m"
    ]


def test_a_block_labelled_norot_is_checked_as_it_plays_unrotated(tmp_path):
    unturned = pp.make_label(type="SET", label="NOROT", value=True)
    path = _written(tmp_path, [(_mT("x", 32, 320e-6), _mT("y", 32, 320e-6), unturned)])
    assert ir.check_limits(path, SYSTEM, rotation=EIGHTH) == []


def test_a_gradient_train_in_a_forbidden_band_is_refused_on_the_axis_it_plays(train):
    # Every window of the train reads alike, so which one is worst is the FFT's
    # rounding; the window it names is not part of the claim.
    (problem,) = ir.check_limits(train, SYSTEM, limits=ir.CheckLimits(bands=(BAND_X,)))
    assert re.match(
        r"gradient 15\.0 mT/m on x exceeds 5\.0 mT/m, band 900-1100 Hz at 17\.9 mT/m;",
        problem,
    )
    assert ir.check_limits(train, SYSTEM, limits=ir.CheckLimits(bands=(BAND_Y,))) == []


@pytest.mark.parametrize(("pairs", "refused"), [(4, False), (16, True)])
def test_a_train_drives_a_band_over_the_20_ms_memory_of_the_resonance(
    tmp_path, pairs, refused
):
    """A 4 ms burst at 1 kHz drives the band too little; 16 ms of it reads over the floor.

    Read over 40 ms, the 16 ms train would read 5.5 mT/m and pass.
    """
    lobes = [(_mT("x", sign * 15, 100e-6, 300e-6),) for sign in (1, -1)]
    path = _written(tmp_path, lobes * pairs + [(pp.make_delay(0.1),)])
    floor_band = safety.ForbiddenBand("x", 900.0, 1100.0, 0.0)
    problems = ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(bands=(floor_band,)))
    assert bool(problems) == refused


@pytest.mark.parametrize(("pairs", "refused"), [(8, False), (10, True)])
def test_a_band_stating_no_amplitude_is_held_to_8_mt_per_m(tmp_path, pairs, refused):
    """An 8 ms burst at 1 kHz reads 5.5 mT/m in the band and passes; 10 ms reads 8.9 and is refused."""
    lobes = [(_mT("x", sign * 15, 100e-6, 300e-6),) for sign in (1, -1)]
    path = _written(tmp_path, lobes * pairs + [(pp.make_delay(0.1),)])
    floor_band = safety.ForbiddenBand("x", 900.0, 1100.0, 0.0)
    problems = ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(bands=(floor_band,)))
    assert bool(problems) == refused


@pytest.mark.parametrize(("spoiler", "refused"), [(False, False), (True, True)])
def test_a_stated_amplitude_limits_the_gradient_while_the_band_holds_a_line(
    tmp_path, spoiler, refused
):
    """A 1 kHz train of 8 mT/m lobes reads 9.5 mT/m in a band stating 12 mT/m.

    The line alone stays under 12; a 30 mT/m spoiler in the same window takes
    the gradient over it, as an echo-spacing lockout reads its amplitude.
    """
    lobes = [(_mT("x", sign * 8, 100e-6, 300e-6),) for sign in (1, -1)]
    middle = [(_mT("x", 30, 300e-6),)] if spoiler else []
    path = _written(tmp_path, lobes * 30 + middle + lobes * 30)
    stated = safety.ForbiddenBand("x", 900.0, 1100.0, 12.0)
    problems = ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(bands=(stated,)))
    assert bool(problems) == refused


def test_the_prescription_moves_a_train_into_the_forbidden_band_of_another_axis(train):
    on_x, on_y = (ir.CheckLimits(bands=(band,)) for band in (BAND_X, BAND_Y))
    assert ir.check_limits(train, SYSTEM, rotation=QUARTER, limits=on_x) == []
    assert len(ir.check_limits(train, SYSTEM, rotation=QUARTER, limits=on_y)) == 1


def test_a_reflected_prescription_is_checked_as_it_plays(train):
    """Reflected onto -y, the train drives the band on y as the quarter turn does."""
    mirrored = np.diag([1.0, -1.0, 1.0]) @ QUARTER
    on_x, on_y = (ir.CheckLimits(bands=(band,)) for band in (BAND_X, BAND_Y))
    assert np.linalg.det(mirrored) == pytest.approx(-1.0)
    assert ir.check_limits(train, SYSTEM, rotation=mirrored, limits=on_x) == []
    assert ir.check_limits(
        train, SYSTEM, rotation=mirrored, limits=on_y
    ) == ir.check_limits(train, SYSTEM, rotation=QUARTER, limits=on_y)


@pytest.mark.parametrize(("pns_limit", "refused"), [(0.8, True), (1.0, False)])
def test_pns_is_refused_from_the_fraction_of_threshold_the_limits_allow(
    tmp_path, pns_limit, refused
):
    # 150 T/m/s for 200 us: 87% of the threshold, read at the raster interval
    # ends, where a ramp's response peaks.
    path = _written(tmp_path, [(_mT("x", 30, 200e-6),), (pp.make_delay(5e-3),)])
    nerve = safety.ChronaxieModel(chronaxie=360e-6, rheobase=20.0, alpha=0.324)
    problems = ir.check_limits(
        path, SYSTEM, limits=ir.CheckLimits(pns=nerve, pns_limit=pns_limit)
    )
    assert problems == (
        ["PNS of 87% of the chronaxie threshold exceeds 80%, on x in block 1"]
        if refused
        else []
    )


def _pulse(degrees, duration=1e-3):
    return pp.make_block_pulse(
        flip_angle=np.deg2rad(degrees), duration=duration, system=SYSTEM
    )


#: Head and local SAR limits that put the reference pulse's local term at 1
#: in a VOP twice its head matrix.
HEAD_LIMIT, LOCAL_LIMIT = 5.0, 10.0


def _limits(vops, **more):
    return ir.CheckLimits(
        vops=vops, vop_head_limit=HEAD_LIMIT, vop_local_limit=LOCAL_LIMIT, **more
    )


def _one_channel_file(tmp_path, metadata=None, global_matrix=((0.5,),)):
    path = tmp_path / "vops.npz"
    np.savez(
        path,
        vops=np.ones((1, 1, 1)),
        global_matrix=np.asarray(global_matrix),
        metadata=np.array(json.dumps(metadata or {})),
    )
    return path


@pytest.fixture
def one_channel(tmp_path):
    """One channel's VOP and head matrix: every ratio is a ratio of RF energy."""
    return _limits(_one_channel_file(tmp_path))


@pytest.mark.parametrize(
    ("pulses", "ratio"),
    [
        ((180,), 1.0),
        ((90,), 0.25),
        ((180, 90), 0.625),
    ],
)
def test_a_repetitions_sar_is_measured_against_the_same_repetition_of_reference_pulses(
    tmp_path, one_channel, pulses, ratio
):
    # A 1 ms hard pulse's energy goes as its flip angle squared, so each pulse
    # counts (flip / 180)^2 of the reference's.
    repetition = [(_pulse(flip),) for flip in pulses] + [(pp.make_delay(9e-3),)]
    path = _written(tmp_path, repetition * 20)
    (found,) = sar_ratios(path, SYSTEM, one_channel)
    assert (found.local_sar, found.global_sar) == pytest.approx((ratio, ratio))


def test_a_longer_pulse_of_the_same_flip_angle_deposits_less_than_the_reference(
    tmp_path, one_channel
):
    # Half the amplitude for twice as long: half the energy.
    path = _written(tmp_path, [(_pulse(180, 2e-3),), (pp.make_delay(9e-3),)] * 20)
    (found,) = sar_ratios(path, SYSTEM, one_channel)
    assert (found.local_sar, found.global_sar) == pytest.approx((0.5, 0.5))


def test_a_sequence_without_rf_has_no_sar_ratio(tmp_path, one_channel):
    path = _written(tmp_path, [(pp.make_delay(1e-3),)] * 5)
    assert sar_ratios(path, SYSTEM, one_channel) == [SarRatio(0.0, 0.0)]


@pytest.mark.parametrize(("default_shim", "ratio"), [(None, 1.0), ((1, 1), 0.5)])
def test_the_reference_pulse_is_played_in_the_default_shim(
    tmp_path, default_shim, ratio
):
    # Two uncoupled channels: a unit-weight pulse on the first alone carries
    # the power of the equal weights whose squares sum to 1, and half that of
    # unit weights on both.
    vops = tmp_path / "vops.npz"
    np.savez(vops, vops=np.eye(2)[None], global_matrix=0.5 * np.eye(2))
    on_first = pp.make_rf_shim([1.0, 0.0])
    path = _written(tmp_path, [(_pulse(180), on_first), (pp.make_delay(9e-3),)] * 20)
    (found,) = sar_ratios(path, SYSTEM, _limits(vops, default_shim=default_shim))
    assert (found.local_sar, found.global_sar) == pytest.approx((ratio, ratio))


def test_vops_given_as_a_model_or_as_their_file_give_the_same_ratios(
    tmp_path, one_channel
):
    path = _written(tmp_path, [(_pulse(90),), (pp.make_delay(9e-3),)] * 20)
    model = _limits(safety.read_vops(one_channel.vops))
    assert sar_ratios(path, SYSTEM, model) == sar_ratios(path, SYSTEM, one_channel)


def test_the_file_s_safety_factor_raises_the_local_ratio_and_not_the_global(
    tmp_path,
):
    vops = _one_channel_file(tmp_path, {"safety_factor": 1.5})
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    (found,) = sar_ratios(path, SYSTEM, _limits(vops))
    assert (found.local_sar, found.global_sar) == pytest.approx((1.5, 1.0))


@pytest.mark.parametrize("head_limit", [3.2, 6.4])
def test_the_local_ratio_goes_with_the_head_limit_over_the_local_limit(
    tmp_path, head_limit
):
    vops = _one_channel_file(tmp_path)
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    limits = ir.CheckLimits(vops=vops, vop_head_limit=head_limit, vop_local_limit=10.0)
    (found,) = sar_ratios(path, SYSTEM, limits)
    assert (found.local_sar, found.global_sar) == pytest.approx(
        (2.0 * head_limit / 10.0, 1.0)
    )


def test_the_local_ratio_is_over_the_body_model_the_reference_heats_least(tmp_path):
    # Two body models, one heated half as much: the drive that puts the
    # reference at the head limit there is twice as large.
    vops = _one_channel_file(tmp_path, global_matrix=[[[0.5]], [[0.25]]])
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    (found,) = sar_ratios(path, SYSTEM, _limits(vops))
    assert (found.local_sar, found.global_sar) == pytest.approx((2.0, 1.0))


@pytest.mark.parametrize(
    ("written_for", "refused"),
    [("Head8Tx/8/0x1a2b3c4d", False), ("Head8Tx/8/0x00000000", True), (None, True)],
)
def test_the_vop_file_must_name_the_transmit_configuration_the_scanner_reports(
    tmp_path, written_for, refused
):
    metadata = {} if written_for is None else {"transmit": written_for}
    vops = _one_channel_file(tmp_path, metadata)
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    limits = _limits(vops, vop_coil="Head8Tx/8/0x1a2b3c4d")
    if refused:
        with pytest.raises(ValueError, match="transmit configuration"):
            sar_ratios(path, SYSTEM, limits)
    else:
        (found,) = sar_ratios(path, SYSTEM, limits)
        assert found.local_sar == pytest.approx(1.0)


def test_sar_ratios_need_the_head_and_local_limits(tmp_path):
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    limits = ir.CheckLimits(vops=_one_channel_file(tmp_path), vop_head_limit=3.2)
    with pytest.raises(ValueError, match="head and local SAR limits"):
        sar_ratios(path, SYSTEM, limits)


def test_sar_ratios_need_the_head_matrices(tmp_path):
    vops = tmp_path / "vops.npz"
    np.savez(vops, vops=np.ones((1, 1, 1)))
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(9e-3),)] * 20)
    with pytest.raises(ValueError, match="global SAR matrices"):
        sar_ratios(path, SYSTEM, _limits(vops))


def test_a_file_that_cannot_be_parsed_is_refused_by_the_checks_and_the_ratios(
    tmp_path, one_channel
):
    path = tmp_path / "sequence.seq"
    path.write_text("[VERSION]\nmajor 1\nminor 5\nrevision 1\n\n[BLOCKS]\n1 a b\n")
    with pytest.raises(ValueError, match="cannot read"):
        ir.check_limits(path, SYSTEM)
    with pytest.raises(ValueError, match="cannot read"):
        sar_ratios(path, SYSTEM, one_channel)


def test_sar_ratios_need_vops(train):
    with pytest.raises(ValueError, match="need VOPs"):
        sar_ratios(train, SYSTEM, ir.CheckLimits())


def test_the_checks_apply_no_sar_limit(tmp_path, one_channel):
    # Thousands of W/kg by the VOP at a drive of 1 per Hz: no SAR limit applies.
    path = _written(tmp_path, [(_pulse(180),), (pp.make_delay(49e-3),)] * 20)
    assert ir.check_limits(path, SYSTEM, limits=one_channel) == []


def test_a_rotation_that_is_not_orthonormal_is_refused(diagonal):
    with pytest.raises(ValueError, match="not orthonormal"):
        ir.check_limits(diagonal, SYSTEM, rotation=np.diag([1.0, 1.0, 1.01]))


def _heard_on(axis, gain=1.0):
    """An acoustic response of ``gain`` Pa per mT/m on one physical axis, to 20 kHz."""
    transfer = np.zeros((3, 4001), complex)
    transfer["xyz".index(axis)] = gain
    return safety.AcousticResponse(transfer, 5.0)


def test_a_repetition_too_loud_on_the_physical_axis_it_plays_on_is_refused(train):
    limits = ir.CheckLimits(acoustic=_heard_on("y"))
    assert ir.check_limits(train, SYSTEM, limits=limits) == []
    problems = ir.check_limits(train, SYSTEM, rotation=QUARTER, limits=limits)
    assert [p.split(" of ")[0] for p in problems] == [
        "A-weighted average sound pressure level"
    ]
    assert "played without end exceeds 99 dB(A)" in problems[0]


def test_the_levels_the_cache_carries_are_those_the_check_holds_to_its_limits(train):
    limits = ir.CheckLimits(acoustic=_heard_on("y"))
    (carried,) = spl_levels(train, SYSTEM, limits, rotation=QUARTER)
    (sequence,) = (s for _, s in ir._checks._read(train))
    pp.TransformFOV(rotation=QUARTER).apply_to_sequence(sequence, in_place=True)
    _, checked = safety.check_spl(sequence, limits.acoustic, system=SYSTEM)
    assert carried.peak_db == pytest.approx(checked.peak, abs=1e-9)
    assert carried.average_dba == pytest.approx(checked.average, abs=1e-9)


def test_an_acoustic_file_is_read_once_per_check_at_its_interval(tmp_path, train):
    import h5py

    path = tmp_path / "response.h5"
    with h5py.File(path, "w") as held:
        for axis in "XYZ":
            held[f"{axis}_AXIS_TRANSFER_FUNCTION"] = np.stack(
                [np.full(4096, 10.0), np.zeros(4096)]
            )
    limits = ir.CheckLimits(acoustic=path, acoustic_interval=30e-6)
    assert limits.acoustic_response().frequency_step == pytest.approx(
        1 / (4096 * 30e-6)
    )
    assert ir.check_limits(train, SYSTEM, limits=limits)


def test_an_acoustic_file_without_its_interval_is_refused(tmp_path):
    with pytest.raises(ValueError, match="acoustic_interval"):
        ir.CheckLimits(acoustic=tmp_path / "response.h5")


def test_levels_handed_to_the_check_are_held_to_its_limits_in_place_of_a_response(
    train,
):
    levels = [SplLevels(150.0, 80.0, (1, 2))]
    assert ir.check_limits(train, SYSTEM, spl_levels=levels) == [
        "peak sound pressure level of 150.0 dB over blocks 1-2 played without end "
        "exceeds 140 dB"
    ]


def test_readouts_closer_than_the_receiver_restarts_are_refused(tmp_path):
    adc = pp.make_adc(100, dwell=10e-6, system=SYSTEM)
    path = _written(tmp_path, [(adc,), (adc,)])
    (problem,) = ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(adc_gap=16e-6))
    assert problem == "ADC gap of 0.0 us before block 2 is under 16 us (1 such gaps)"
    spaced = _written(tmp_path, [(adc,), (pp.make_delay(20e-6),), (adc,)])
    assert ir.check_limits(spaced, SYSTEM, limits=ir.CheckLimits(adc_gap=16e-6)) == []


def test_a_block_playing_an_rf_pulse_and_an_adc_is_refused(tmp_path):
    rf = pp.make_block_pulse(0.1, duration=200e-6, system=SYSTEM)
    adc = pp.make_adc(10, dwell=10e-6, delay=pp.calc_duration(rf), system=SYSTEM)
    problems = ir.check_limits(_written(tmp_path, [(rf, adc)]), SYSTEM)
    assert any(
        p == "RF pulse and ADC in one block, block 1 (1 such blocks)" for p in problems
    )


def test_an_rf_pulse_peaking_above_the_coil_s_b1_limit_is_refused(tmp_path):
    rf = pp.make_block_pulse(np.pi / 2, duration=200e-6, system=SYSTEM)
    path = _written(tmp_path, [(rf,)])
    limited = pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        max_b1=25,
        b1_unit="uT",
    )
    assert ir.check_limits(path, limited) == [
        "peak B1 of 29.4 uT in block 1 exceeds 25.0 uT"
    ]
    assert ir.check_limits(path, SYSTEM) == []


def test_an_arbitrary_gradient_longer_than_the_waveform_memory_is_refused(tmp_path):
    wave = 1e-3 * SYSTEM.gamma * np.sin(np.linspace(0.0, np.pi, 1000))
    grad = pp.make_arbitrary_grad("z", wave, first=0.0, last=0.0, system=SYSTEM)
    path = _written(tmp_path, [(grad,)])
    # 1000 samples on the 20 us raster: 20 ms.
    assert ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(wave_memory=10e-3)) == [
        "arbitrary gradient of 20 ms on z in block 1 exceeds 10 ms of memory"
    ]
    assert ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(wave_memory=20e-3)) == []


def test_a_gradient_step_at_a_block_boundary_is_a_timing_problem(tmp_path):
    ramp = pp.make_extended_trapezoid(
        "x", times=[0.0, 500e-6, 1e-3], amplitudes=[0.0, 3e5, 3e5], system=SYSTEM
    )
    (problem,) = ir.check_limits(
        _written(tmp_path, [(ramp,), (pp.make_delay(1e-3),)]), SYSTEM
    )
    assert re.fullmatch(
        r"timing: gx steps 7\.0 mT/m into block 2, \d+ > 150 T/m/s", problem
    )
    assert len(problem) <= 79


def test_a_band_refusal_names_the_periods_that_clear_it(tmp_path):
    lobes = [(_mT("x", sign * 15, 100e-6, 300e-6),) for sign in (1, -1)]
    path = _written(tmp_path, lobes * 16 + [(pp.make_delay(0.1),)])
    band = safety.ForbiddenBand("x", 900.0, 1100.0, 0.0)
    (problem,) = ir.check_limits(path, SYSTEM, limits=ir.CheckLimits(bands=(band,)))
    assert "below 0.91 ms or above 1.11 ms" in problem
