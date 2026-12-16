"""Which repetitions share a segment: those whose blocks play the same pulses."""

import math

import numpy as np
import pypulseqpp as pp
import pytest
from conftest import segments_off_their_instances

from pulserver import ir
from pulserver.ir._convert import played_time

SYSTEM = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0)
REPETITIONS = 6


def _readout():
    gx = pp.make_trapezoid("x", flat_area=64 / 0.22, flat_time=3.2e-3, system=SYSTEM)
    rewinder = pp.make_trapezoid("x", area=-gx.area / 2, duration=1e-3, system=SYSTEM)
    return rewinder, gx


def _adc(samples, gx):
    return pp.make_adc(samples, duration=3.2e-3, delay=gx.rise_time, system=SYSTEM)


def _excitation():
    return pp.make_block_pulse(
        math.pi / 12, duration=1e-3, use="excitation", system=SYSTEM
    )


def _sequence(repetition):
    """``REPETITIONS`` repetitions, the blocks of each listed by ``repetition(index)``."""
    seq = pp.Sequence(SYSTEM)
    for index in range(REPETITIONS):
        for events in repetition(index):
            seq.add_block(*events)
    return seq


def _played(tmp_path, seq):
    path = tmp_path / "scan.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return ir.played_blocks(path, waveforms=True)


def test_repetitions_that_play_different_pulses_each_play_their_own(tmp_path):
    """A sinc and a Gaussian excitation of one duration, in turn."""
    pulses = (
        pp.make_sinc_pulse(math.pi / 6, duration=2e-3, use="excitation", system=SYSTEM),
        pp.make_gauss_pulse(
            math.pi / 6, duration=2e-3, use="excitation", system=SYSTEM
        ),
    )
    rewinder, gx = _readout()
    seq = _sequence(
        lambda index: ((pulses[index % 2],), (rewinder,), (gx, _adc(64, gx)))
    )

    played = _played(tmp_path, seq)

    for block, (start, stop) in enumerate(played["rf_span"]):
        rf = seq.get_block(block + 1).rf
        if rf is None:
            assert start == stop
            continue
        peak = np.abs(rf.signal).max()
        np.testing.assert_allclose(
            played["rf_waveform_hz"][start:stop], rf.signal, rtol=0, atol=1e-5 * peak
        )
    assert played["segment"][0] != played["segment"][3]


def test_repetitions_whose_gradients_differ_in_timing_each_play_their_own(tmp_path):
    """Two spoilers filling blocks of one duration, the second after a delay."""
    rewinder, gx = _readout()
    spoilers = (
        pp.make_trapezoid(
            "z", amplitude=1e4, rise_time=1e-4, flat_time=1.8e-3, system=SYSTEM
        ),
        pp.make_trapezoid(
            "z",
            amplitude=1e4,
            rise_time=1e-4,
            flat_time=1.3e-3,
            delay=5e-4,
            system=SYSTEM,
        ),
    )
    seq = _sequence(
        lambda index: (
            (_excitation(),),
            (rewinder,),
            (gx, _adc(64, gx)),
            (spoilers[index % 2],),
        )
    )

    played = _played(tmp_path, seq)

    for block in range(3, 4 * REPETITIONS, 4):
        spoiler = spoilers[(block // 4) % 2]
        start, stop = played["gradient_span"][block, 2]
        corners = spoiler.delay + np.cumsum(
            [0.0, spoiler.rise_time, spoiler.flat_time, spoiler.fall_time]
        )
        np.testing.assert_allclose(
            played["gradient_time_us"][start:stop], 1e6 * corners, atol=1e-3
        )


def test_a_readout_digitised_two_ways_after_dummy_shots_plays_as_designed(tmp_path):
    """The dummies acquire nothing, so they stand in for either readout."""
    rewinder, gx = _readout()
    readouts = (_adc(64, gx), _adc(128, gx))

    def repetition(index):
        readout = (gx,) if index < 2 else (gx, readouts[index % 2])
        return (_excitation(),), (rewinder,), readout

    seq = _sequence(repetition)

    played = _played(tmp_path, seq)

    designed = [
        0 if seq.get_block(i).adc is None else seq.get_block(i).adc.num_samples
        for i in range(1, 3 * REPETITIONS + 1)
    ]
    assert played["adc_samples"].tolist() == designed


def _pulse_per_shot(shots):
    """A sinc pulse of its own per shot, in blocks of one duration."""
    read = pp.make_trapezoid("x", area=1000, duration=2e-3, system=SYSTEM)
    seq = pp.Sequence(SYSTEM)
    for shot in range(shots):
        seq.add_block(
            pp.make_sinc_pulse(
                math.pi / 6,
                duration=1e-3,
                time_bw_product=2 + 0.05 * shot,
                system=SYSTEM,
            )
        )
        seq.add_block(read)
    return seq


def test_shots_with_a_pulse_of_their_own_each_play_it(tmp_path):
    """pypulseqpp finds the repetition by structure: no definition recurs."""
    seq = _pulse_per_shot(4)

    played = _played(tmp_path, seq)

    for block in range(0, 8, 2):
        start, stop = played["rf_span"][block]
        signal = seq.get_block(block + 1).rf.signal
        np.testing.assert_allclose(
            played["rf_waveform_hz"][start:stop],
            signal,
            rtol=0,
            atol=1e-5 * np.abs(signal).max(),
        )
    unit = ir.segmentation(tmp_path / "scan.seq", SYSTEM)["subsequences"][0]
    assert unit["tr_size"] == seq.repetition()[0] == 2


def test_arbitrary_gradients_of_two_lengths_in_turn_each_play_at_their_own(tmp_path):
    """In blocks of one duration, so the two differ only in what the gradient plays."""
    rewinder, gx = _readout()
    raster = SYSTEM.grad_raster_time
    lengths = (100, 60)
    arms = [
        pp.make_arbitrary_grad(
            "y",
            5e3 * np.sin(np.pi * (np.arange(count) + 0.5) / count),
            first=0,
            last=0,
            system=SYSTEM,
        )
        for count in lengths
    ]
    seq = _sequence(
        lambda index: (
            (_excitation(),),
            (arms[index % 2], pp.make_delay(max(lengths) * raster)),
            (rewinder,),
            (gx, _adc(64, gx)),
        )
    )

    played = _played(tmp_path, seq)

    for block in range(1, 4 * REPETITIONS, 4):
        arm = arms[(block // 4) % 2]
        start, stop = played["gradient_span"][block, 1]
        area = np.trapezoid(
            played["gradient_waveform_hz_per_m"][start:stop],
            1e-6 * played["gradient_time_us"][start:stop],
        )
        assert area == pytest.approx(arm.area, rel=1e-5)


def test_more_pulses_at_one_position_than_a_segment_holds_prepared_are_refused(
    tmp_path,
):
    seq = _pulse_per_shot(65)
    path = tmp_path / "scan.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="too many distinct pulse patterns"):
        ir.convert(path, SYSTEM)


def _crusher():
    return pp.make_trapezoid("z", area=1e3, duration=2e-3, system=SYSTEM)


def _segment_of_each_block(tmp_path, repetition):
    """The segment each block of the first repetition plays, as listed by ``repetition(0)``."""
    played = _played(tmp_path, _sequence(repetition))
    return played["segment"][: len(repetition(0))].tolist()


def test_a_spin_echo_plays_its_excitation_refocusing_and_readout_in_one_segment(
    tmp_path,
):
    rewinder, gx = _readout()
    refocusing = pp.make_block_pulse(
        math.pi,
        duration=2e-3,
        phase_offset=math.pi / 2,
        use="refocusing",
        system=SYSTEM,
    )
    segments = _segment_of_each_block(
        tmp_path,
        lambda index: (
            (_excitation(),),
            (rewinder,),
            (_crusher(),),
            (refocusing,),
            (_crusher(),),
            (gx, _adc(64, gx)),
            (_crusher(),),
            (pp.make_delay(5e-3),),
        ),
    )

    assert len(set(segments[:7])) == 1


def test_a_fat_saturation_plays_in_the_segment_of_the_excitation_it_leads(tmp_path):
    rewinder, gx = _readout()
    saturation = pp.make_gauss_pulse(
        math.pi / 2,
        duration=4e-3,
        freq_offset=-440.0,
        use="saturation",
        system=SYSTEM,
    )
    segments = _segment_of_each_block(
        tmp_path,
        lambda index: (
            (saturation,),
            (_crusher(),),
            (_excitation(),),
            (rewinder,),
            (gx, _adc(64, gx)),
            (_crusher(),),
            (pp.make_delay(5e-3),),
        ),
    )

    assert len(set(segments[:6])) == 1


def test_a_t2_preparation_is_not_cut_between_its_pulses(tmp_path):
    rewinder, gx = _readout()

    def pulse(flip, phase):
        return pp.make_block_pulse(
            flip, duration=1e-3, phase_offset=phase, use="preparation", system=SYSTEM
        )

    segments = _segment_of_each_block(
        tmp_path,
        lambda index: (
            (pulse(math.pi / 2, 0.0),),
            (pp.make_delay(10e-3),),
            (pulse(math.pi, math.pi / 2),),
            (pp.make_delay(20e-3),),
            (pulse(math.pi, math.pi / 2),),
            (pp.make_delay(10e-3),),
            (pulse(math.pi / 2, math.pi),),
            (_crusher(),),
            (_excitation(),),
            (rewinder,),
            (gx, _adc(64, gx)),
            (_crusher(),),
            (pp.make_delay(5e-3),),
        ),
    )

    assert len(set(segments[:12])) == 1


def test_a_readout_ends_its_segment_at_the_last_join_at_rest_before_the_next_pulse(
    tmp_path,
):
    """The spoiler after a readout plays in its segment; the next excitation opens one."""
    rewinder, gx = _readout()
    path = tmp_path / "scan.seq"
    _sequence(
        lambda index: (
            (_excitation(),),
            (rewinder,),
            (gx, _adc(64, gx)),
            (_crusher(),),
        )
    ).write(str(path))
    ir.convert(path, SYSTEM)

    segments = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["segments"]

    assert [(s["start_block"], s["num_blocks"]) for s in segments] == [(0, 4)]


needs_pack_sections = pytest.mark.skipif(
    not hasattr(pp.Sequence, "pack_sections"),
    reason="this pypulseqpp reads no PACK_START and PACK_END labels",
)

#: A sequencer that takes 100 us between segment instances, as
#: ``tests/test_played_time.py`` states it.
TIMING = ir.SequencerTiming(
    gap_us=100,
    tail_us=4,
    min_wait_us=500,
    raster_us=4,
    rf_tail_us=248,
    adc_tail_us=250,
    quiet_margin_us=4,
)


def _packed(blocks, starts, ends):
    """``REPETITIONS`` repetitions of ``blocks``, ``PACK_START`` and ``PACK_END`` at the given 0-based blocks."""
    start = pp.make_label("PACK_START", "SET", 1)
    end = pp.make_label("PACK_END", "SET", 1)
    seq = pp.Sequence(SYSTEM)
    for index in range(REPETITIONS):
        for position, events in enumerate(blocks):
            block = index * len(blocks) + position
            labels = [start] * (block in starts) + [end] * (block in ends)
            seq.add_block(*events, *labels)
    return seq


def _spoiled_repetition():
    rewinder, gx = _readout()
    return ((_excitation(),), (rewinder,), (gx, _adc(64, gx)), (_crusher(),))


def _segment_spans(tmp_path, seq, **options):
    path = tmp_path / "scan.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM, **options)
    segments = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["segments"]
    return [(s["start_block"], s["num_blocks"]) for s in segments]


@needs_pack_sections
def test_a_packed_section_keeps_the_join_before_each_excitation_inside_one_segment(
    tmp_path,
):
    seq = _packed(_spoiled_repetition(), starts={0}, ends={4 * REPETITIONS - 1})

    assert _segment_spans(tmp_path, seq) == [(0, 4 * REPETITIONS)]


@needs_pack_sections
def test_contiguous_packed_sections_are_cut_exactly_where_one_ends_and_the_next_starts(
    tmp_path,
):
    seq = _packed(_spoiled_repetition(), starts={0, 8}, ends={7, 4 * REPETITIONS - 1})

    spans = _segment_spans(tmp_path, seq)
    played = ir.played_blocks(tmp_path / "scan.seq")["segment"]

    assert spans == [(0, 8), (8, 4 * REPETITIONS - 8)]
    assert played.tolist() == [0] * 8 + [1] * (4 * REPETITIONS - 8)


@needs_pack_sections
def test_packed_sections_repeated_every_two_repetitions_play_one_segment_twice_over(
    tmp_path,
):
    seq = _packed(
        _spoiled_repetition(),
        starts=set(range(0, 4 * REPETITIONS, 8)),
        ends=set(range(7, 4 * REPETITIONS, 8)),
    )

    assert _segment_spans(tmp_path, seq) == [(0, 8)]


@needs_pack_sections
def test_a_packed_section_starting_under_a_gradient_is_refused(tmp_path):
    """The readout's gradient is ramped up in the block before it."""
    ramp = pp.make_extended_trapezoid(
        "x", times=np.array([0.0, 2e-4]), amplitudes=np.array([0.0, 2e4]), system=SYSTEM
    )
    flat = pp.make_extended_trapezoid(
        "x",
        times=np.array([0.0, 3.2e-3, 3.4e-3]),
        amplitudes=np.array([2e4, 2e4, 0.0]),
        system=SYSTEM,
    )
    adc = pp.make_adc(64, duration=3.2e-3, system=SYSTEM)
    blocks = ((_excitation(),), (ramp,), (flat, adc), (_crusher(),))
    seq = _packed(blocks, starts={2}, ends={4 * REPETITIONS - 1})
    path = tmp_path / "scan.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="packed section starts or ends") as refused:
        ir.convert(path, SYSTEM)
    assert "section starting at block 3" in str(refused.value)


@needs_pack_sections
def test_a_rotation_change_inside_a_packed_section_is_refused(tmp_path):
    rewinder, gx = _readout()
    blocks = (
        (_excitation(), pp.make_label("NOROT", "SET", 0)),
        (rewinder,),
        (gx, _adc(64, gx), pp.make_label("NOROT", "SET", 1)),
        (_crusher(),),
    )
    seq = _packed(blocks, starts={0}, ends={4 * REPETITIONS - 1})
    path = tmp_path / "scan.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="changes inside a packed section"):
        ir.convert(path, SYSTEM)


@needs_pack_sections
def test_a_long_pure_delay_inside_a_packed_section_stays_one_of_its_blocks(tmp_path):
    blocks = (*_spoiled_repetition(), (pp.make_delay(5e-3),))
    last = len(blocks) * REPETITIONS - 1
    unpacked = _segment_spans(tmp_path, _packed(blocks, set(), set()), timing=TIMING)

    packed = _segment_spans(tmp_path, _packed(blocks, {0}, {last}), timing=TIMING)

    assert unpacked == [(0, 4), (4, 1)]
    assert packed == [(0, last + 1)]


@needs_pack_sections
@pytest.mark.parametrize(
    "delay_us, spans",
    [(200, [(0, 5)]), (1000, [(0, 4), (4, 1)])],
    ids=["its quiet tail", "a wait of its own"],
)
def test_a_pure_delay_after_a_packed_section_is_its_quiet_tail_unless_it_is_a_wait_of_its_own(
    tmp_path, delay_us, spans
):
    """Each repetition packs the spoiled readout, whose crusher plays to the end of its block."""
    blocks = (*_spoiled_repetition(), (pp.make_delay(delay_us * 1e-6),))
    size = len(blocks) * REPETITIONS
    seq = _packed(
        blocks,
        starts=set(range(0, size, len(blocks))),
        ends=set(range(len(blocks) - 2, size, len(blocks))),
    )
    path = _written(tmp_path, seq, timing=TIMING)

    segments = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["segments"]
    played = played_time(path, SYSTEM, TIMING)

    assert [(s["start_block"], s["num_blocks"]) for s in segments] == spans
    assert played.extra == pytest.approx(0.0, abs=1e-9)


@needs_pack_sections
def test_a_packed_section_followed_at_once_by_another_is_refused_under_a_sequencer_gap(
    tmp_path,
):
    """Its crusher plays to the end of its last block, leaving the gap no silence."""
    seq = _packed(_spoiled_repetition(), starts={0, 8}, ends={7, 4 * REPETITIONS - 1})
    path = tmp_path / "scan.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="ends at block 8") as refused:
        ir.convert(path, SYSTEM, timing=TIMING)
    assert "segment 1 follows at once" in str(refused.value)


def _with_delay(delay_us):
    """The spoiled repetition with a pure delay of ``delay_us`` after its excitation."""
    excitation, *rest = _spoiled_repetition()
    return (excitation, (pp.make_delay(delay_us * 1e-6),), *rest)


def _closed(blocks, closing_us=120):
    """``blocks`` closed by a pure delay of ``closing_us``, which covers ``TIMING``'s gap."""
    return (*blocks, (pp.make_delay(closing_us * 1e-6),))


def _written(tmp_path, seq, **options):
    path = tmp_path / "scan.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM, **options)
    return path


def test_a_repetition_closed_by_a_delay_longer_than_one_inside_it_ends_on_its_own_silence(
    tmp_path,
):
    """The 60 us delay comes first in the file; the closing 120 us covers the gap."""
    blocks = _closed(_with_delay(60))
    path = _written(tmp_path, _sequence(lambda index: blocks), timing=TIMING)

    segments = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["segments"]
    repetition = ir.played_blocks(path)["duration_us"][: len(blocks)].sum()

    assert [s["num_blocks"] for s in segments] == [len(blocks)]
    assert segments[0]["duration_us"] == repetition


@pytest.mark.parametrize(
    "delay_us", [200, 1000], ids=["inside the segment", "a wait segment of its own"]
)
def test_a_segment_lasts_what_its_repetition_plays_after_a_longer_delay_first_in_the_file(
    tmp_path, delay_us
):
    path = _written(
        tmp_path, _sequence(lambda index: _closed(_with_delay(delay_us))), timing=TIMING
    )

    assert segments_off_their_instances(path) == []


@pytest.mark.parametrize(
    "step_us", [0, 20], ids=["one length", "a length per repetition"]
)
def test_a_pure_delay_between_pulses_is_defined_at_its_own_length_after_a_longer_wait(
    tmp_path, step_us
):
    """The readout follows the excitation by its own delay, not by the 2 ms wait that opens the file."""
    seq = _sequence(lambda index: _with_delay(200 + step_us * index))
    opened = pp.Sequence(SYSTEM)
    opened.add_block(pp.make_delay(2e-3))
    for index in range(1, len(seq.block_durations) + 1):
        opened.add_block(seq.get_block(index))
    path = _written(tmp_path, opened)

    delays = ir.played_blocks(path)["duration_us"][2 :: len(_with_delay(200))]

    assert segments_off_their_instances(path) == []
    assert delays.tolist() == [200 + step_us * index for index in range(REPETITIONS)]
