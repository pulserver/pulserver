"""The time a chain plays under a sequencer's segment timing, and the cuts that cannot keep it."""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest
from pypulseqpp import sequences

from pulserver import ir
from pulserver.ir._convert import played_time

SYSTEM = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=150.0,
    slew_unit="T/m/s",
    B0=3.0,
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
# 100 us after every segment, an active one 4 us past its blocks, a pure
# delay's wait never under 500 us, on a 4 us raster; a segment ended early
# inside its quiet tail keeps 4 us of it, with the playout busy 248 us past an
# RF pulse, 250 us past a readout and 160 us past a digital output.
TIMING = ir.SequencerTiming(
    gap_us=100,
    tail_us=4,
    min_wait_us=500,
    raster_us=4,
    rf_tail_us=248,
    adc_tail_us=250,
    quiet_margin_us=4,
    trigger_tail_us=160,
)
#: The silence a segment ends on for its gap to fall in it.
QUIET_US = TIMING.gap_us + TIMING.tail_us + TIMING.quiet_margin_us


def _written(path, blocks, repetitions=3):
    """``repetitions`` copies of ``blocks``, each a tuple of events, written to ``path``."""
    seq = pp.Sequence(SYSTEM)
    for _ in range(repetitions):
        for events in blocks:
            seq.add_block(*events)
    return Path(sequences.write(path, [seq])[0])


def _excitation():
    return pp.make_block_pulse(
        math.pi / 12, duration=4e-4, use="excitation", system=SYSTEM
    )


def _readout(quiet=0.0):
    """A readout, in a block ``quiet`` s longer than its last sample."""
    adc = pp.make_adc(num_samples=64, duration=3.2e-3, system=SYSTEM)
    return (adc, pp.make_delay(3.2e-3 + quiet)) if quiet else (adc,)


def _spoiler():
    return pp.make_trapezoid("z", area=1e3, duration=2e-3, system=SYSTEM)


def _repetition(delay):
    """An excitation, a readout and a spoiler ending at its block's end, then ``delay`` s."""
    blocks = [(_excitation(),), _readout(), (_spoiler(),)]
    if delay:
        blocks.append((pp.make_delay(delay),))
    return blocks


def _waits(path):
    """The duration of every pure delay a written cache plays as a segment of its own, in µs."""
    segments = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["segments"]
    played = ir.played_blocks(path)
    waits = {index for index, s in enumerate(segments) if s["pure_delay"]}
    return [
        int(d)
        for s, d in zip(played["segment"], played["duration_us"], strict=True)
        if int(s) in waits
    ]


def test_a_long_delay_is_a_wait_of_its_own_that_gives_the_gap_back_exactly(tmp_path):
    path = _written(tmp_path / "long.seq", _repetition(2e-3))
    ir.convert(path, SYSTEM, timing=TIMING)
    played = played_time(path, SYSTEM, TIMING)

    assert _waits(path) == [2000] * 3
    assert played.extra == 0.0


def test_a_short_delay_after_a_spoiler_stays_in_its_segment_as_its_quiet_tail(
    tmp_path,
):
    path = _written(tmp_path / "short.seq", _repetition(2e-4))
    ir.convert(path, SYSTEM, timing=TIMING)
    played = played_time(path, SYSTEM, TIMING)

    assert _waits(path) == []
    assert played.extra == 0.0


def test_a_short_delay_leading_a_repetition_stays_in_the_segment_it_leads(tmp_path):
    spoiler = _spoiler()
    blocks = [
        (pp.make_delay(3e-4),),
        (_excitation(),),
        _readout(),
        (spoiler, pp.make_delay(pp.calc_duration(spoiler) + QUIET_US * 1e-6)),
    ]
    path = _written(tmp_path / "leading.seq", blocks)
    ir.convert(path, SYSTEM, timing=TIMING)

    segment = ir.played_blocks(path)["segment"]
    assert _waits(path) == []
    assert segment[0] == segment[1]
    assert played_time(path, SYSTEM, TIMING).extra == 0.0


def test_back_to_back_segments_are_refused_naming_the_segment_and_what_ends_it(
    tmp_path,
):
    path = _written(tmp_path / "packed.seq", _repetition(0.0))

    with pytest.raises(
        ValueError, match="cannot keep the time its file states"
    ) as refused:
        ir.convert(path, SYSTEM, timing=TIMING)

    assert "ends at block 3, 0 us after its gradient on z returns to zero" in str(
        refused.value
    )
    assert f"{QUIET_US} us missing" in str(refused.value)
    assert not path.with_suffix(".pseg").exists()
    with pytest.raises(ValueError, match="cannot keep the time its file states"):
        played_time(path, SYSTEM, TIMING)


def test_a_readout_ending_its_segment_counts_the_time_the_playout_keeps_busy(
    tmp_path,
):
    quiet = TIMING.adc_tail_us + 50
    path = _written(tmp_path / "busy.seq", [(_excitation(),), _readout(quiet * 1e-6)])

    with pytest.raises(ValueError) as refused:
        ir.convert(path, SYSTEM, timing=TIMING)

    assert f"50 us after its readout and {TIMING.adc_tail_us} us busy" in str(
        refused.value
    )
    assert f"{QUIET_US - 50} us missing" in str(refused.value)


def test_a_segment_ending_on_enough_silence_plays_its_blocks_exactly(tmp_path):
    quiet = TIMING.adc_tail_us + QUIET_US
    path = _written(tmp_path / "quiet.seq", [(_excitation(),), _readout(quiet * 1e-6)])
    ir.convert(path, SYSTEM, timing=TIMING)
    played = played_time(path, SYSTEM, TIMING)

    assert played.extra == 0.0
    assert played.segment_starts == 3


def _output(after_us):
    """A block whose digital output, 20 us in and 100 us long, ends ``after_us`` µs before it does."""
    output = pp.make_digital_output_pulse("ext1", delay=20e-6, duration=100e-6)
    return (output, pp.make_delay((120 + after_us) * 1e-6))


def test_an_output_ending_its_segment_counts_the_time_the_playout_keeps_busy(
    tmp_path,
):
    quiet = TIMING.trigger_tail_us + 52
    path = _written(
        tmp_path / "output.seq", [(_excitation(),), _readout(), _output(quiet)]
    )

    with pytest.raises(ValueError) as refused:
        ir.convert(path, SYSTEM, timing=TIMING)

    assert f"52 us after its output trigger and {TIMING.trigger_tail_us} us busy" in (
        str(refused.value)
    )
    assert f"{QUIET_US - 52} us missing" in str(refused.value)


def test_a_segment_ending_on_enough_silence_after_its_output_plays_its_blocks_exactly(
    tmp_path,
):
    quiet = TIMING.trigger_tail_us + QUIET_US
    path = _written(
        tmp_path / "output.seq", [(_excitation(),), _readout(), _output(quiet)]
    )
    ir.convert(path, SYSTEM, timing=TIMING)

    assert played_time(path, SYSTEM, TIMING).extra == 0.0


def test_an_output_busy_past_the_end_of_its_segment_is_refused_naming_its_block(
    tmp_path,
):
    """The wait after the segment gives its gap back, but the output outlasts the segment."""
    blocks = [
        (_excitation(),),
        _readout(),
        _output(TIMING.trigger_tail_us - 40),
        (pp.make_delay(2e-3),),
    ]
    path = _written(tmp_path / "outlasting.seq", blocks)

    with pytest.raises(
        ValueError, match="past the end of its segment instance"
    ) as refused:
        ir.convert(path, SYSTEM, timing=TIMING)

    assert "the output trigger at block 3 of subsequence 0" in str(refused.value)
    assert "40 us past the end of segment" in str(refused.value)
    assert not path.with_suffix(".pseg").exists()
    ir.convert(path, SYSTEM, timing=dataclasses.replace(TIMING, trigger_tail_us=0))


def test_an_instance_whose_closing_delay_plays_shorter_than_its_outputs_busy_time_is_refused(
    tmp_path,
):
    """A short closing delay is a block of its segment, played at each instance's own length."""
    seq = pp.Sequence(SYSTEM)
    for closing in (300e-6, 300e-6, 20e-6):
        seq.add_block(_excitation())
        seq.add_block(*_readout())
        seq.add_block(*_output(TIMING.trigger_tail_us - 40))
        seq.add_block(pp.make_delay(closing))
    path = Path(sequences.write(tmp_path / "closing.seq", [seq])[0])

    with pytest.raises(
        ValueError, match="past the end of its segment instance"
    ) as refused:
        ir.convert(path, SYSTEM, timing=TIMING)

    assert "the output trigger at block 11 of subsequence 0" in str(refused.value)
    assert "20 us past the end of segment" in str(refused.value)


def test_a_short_delay_alone_between_waits_that_cannot_wait_is_refused(tmp_path):
    blocks = [*_repetition(2e-3), (pp.make_delay(3e-4),)]
    path = _written(tmp_path / "alone.seq", blocks)

    with pytest.raises(ValueError, match="the 300 us pure delay at block 5"):
        ir.convert(path, SYSTEM, timing=TIMING)


def test_a_gradient_ending_on_its_last_corner_leaves_the_silence_after_it(tmp_path):
    """A gradient ending within the rest tolerance at its block's edge is active to that edge."""
    amplitude = 0.3 * SYSTEM.max_grad
    ramp = pp.make_extended_trapezoid(
        "x",
        times=np.array([0.0, 1e-4, 3e-4, 5e-4]),
        amplitudes=np.array([0.0, amplitude, amplitude, 50.0]),
        system=SYSTEM,
    )
    path = _written(
        tmp_path / "corner.seq", [(ramp,), (pp.make_delay(QUIET_US * 1e-6),)]
    )
    ir.convert(path, SYSTEM, timing=TIMING)

    assert played_time(path, SYSTEM, TIMING).extra == 0.0


def test_no_conversion_plays_a_wait_shorter_than_the_shortest_wait_segment(tmp_path):
    """A pure delay too short to give its gaps back stays an ordinary block, wherever it falls."""
    blocks = [
        (pp.make_delay(4e-4),),
        *_repetition(6e-4),
        (pp.make_delay(TIMING.shortest_wait_segment_us * 1e-6),),
    ]
    path = _written(tmp_path / "mixed.seq", blocks)
    ir.convert(path, SYSTEM, timing=TIMING)

    assert _waits(path) == [TIMING.shortest_wait_segment_us] * 3


def test_the_shortest_wait_segment_gives_back_two_gaps_and_a_tail_and_still_waits():
    assert TIMING.shortest_wait_segment_us == (
        TIMING.min_wait_us + 2 * TIMING.gap_us + TIMING.tail_us
    )


def test_the_timing_refuses_negative_times():
    with pytest.raises(ValueError):
        ir.SequencerTiming(gap_us=-1)
    with pytest.raises(ValueError):
        ir.SequencerTiming(gap_us=100, raster_us=0)


def test_the_timing_refuses_a_gap_off_its_raster():
    with pytest.raises(ValueError, match="raster"):
        ir.SequencerTiming(gap_us=250, tail_us=4, raster_us=4)


def test_without_a_timing_nothing_is_refused_and_every_edge_delay_is_a_wait(tmp_path):
    path = _written(tmp_path / "free.seq", _repetition(2e-4))
    ir.convert(path, SYSTEM)

    assert _waits(path) == [200] * 3
