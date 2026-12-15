"""Where a playout holds the waves, and the samples it loads into them."""

import itertools
import math

import numpy as np
import pypulseqpp as pp
import pytest

from pulserver import ir
from pulserver.ir import WaveBudget
from pulserver.ir._waves import sample_wave

SYSTEM = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0)
# A playout raster other than the file's, as a scanner's may be.
RASTER_US = 4.0
SPOKES = 8
LOTS = 10**6


def _radial(path, spokes=SPOKES, rotate=True, sweep=True):
    """A spoke per repetition, turned about z by its own angle.

    With ``sweep``, a y lobe of another shape plays under the x lobe of each
    block, so every turn mixes two shapes on each board and plays a waveform
    of its own there.
    """
    gx = pp.make_trapezoid("x", flat_area=64 / 0.22, flat_time=3.2e-3, system=SYSTEM)
    prephaser = pp.make_trapezoid("x", area=-gx.area / 2, duration=1e-3, system=SYSTEM)
    adc = pp.make_adc(64, duration=3.2e-3, delay=gx.rise_time, system=SYSTEM)
    pulse = pp.make_block_pulse(
        math.pi / 12, duration=1e-3, use="excitation", system=SYSTEM
    )
    swept = [[], []]
    if sweep:
        swept = [
            [
                pp.make_trapezoid(
                    "y", area=area, duration=pp.calc_duration(lobe), system=SYSTEM
                )
            ]
            for area, lobe in ((-gx.area / 8, prephaser), (gx.area / 8, gx))
        ]
    seq = pp.Sequence(SYSTEM)
    for spoke in range(spokes):
        turn = [pp.make_rotation(math.pi * (spoke + 0.5) / spokes)] if rotate else []
        seq.add_block(pulse)
        seq.add_block(prephaser, *swept[0], *turn)
        seq.add_block(gx, *swept[1], adc, *turn)
        seq.add_block(pp.make_delay(2e-3))
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


@pytest.fixture(name="radial")
def radial_fixture(tmp_path):
    return _radial(tmp_path / "radial.seq")


def _plan(path, max_samples=LOTS, **loading):
    return ir.plan_waves(path, WaveBudget(max_samples, RASTER_US, **loading))


def _tiles(regions, axis):
    """Whether the regions holding ``axis`` fill its memory from 0 without overlap."""
    spans = sorted(
        (r["offset"][axis], r["offset"][axis] + r["samples"])
        for r in regions
        if r["offset"][axis] >= 0
    )
    starts = [start for start, _ in spans]
    return not spans or starts == [0] + [stop for _, stop in spans[:-1]]


def test_a_scan_without_rotations_holds_no_waves(tmp_path):
    path = _radial(tmp_path / "cartesian.seq", rotate=False)
    plan = _plan(path, max_samples=0)
    assert plan["mode"] == "none"
    assert plan["samples"] == (0, 0, 0)


def test_a_spoke_turned_in_the_plane_plays_one_wave_at_every_angle(tmp_path):
    """The turn only rescales each board, so it moves into the amplitudes."""
    path = _radial(tmp_path / "spokes.seq", sweep=False)
    (waves,) = _plan(path)["waves"]
    assert len(waves) == 2
    played = ir.played_blocks(path)
    waved = played["wave"] >= 0
    angles = np.pi * (np.arange(SPOKES) + 0.5) / SPOKES
    readout = played["gradient_hz_per_m"][waved][1::2]
    np.testing.assert_allclose(
        readout[:, 1] / readout[:, 0], np.tan(angles), rtol=1e-4, atol=1e-6
    )


def test_a_partition_lobe_scaled_per_partition_plays_one_wave(tmp_path):
    """The z board is reached by z alone, so each partition only rescales it."""
    gx = pp.make_trapezoid("x", flat_area=64 / 0.22, flat_time=3.2e-3, system=SYSTEM)
    gz = pp.make_trapezoid(
        "z", area=100.0, duration=pp.calc_duration(gx), system=SYSTEM
    )
    adc = pp.make_adc(64, duration=3.2e-3, delay=gx.rise_time, system=SYSTEM)
    seq = pp.Sequence(SYSTEM)
    for spoke, kz in itertools.product(range(4), (-1.0, -0.5, 0.25, 1.0)):
        turn = pp.make_rotation(math.pi * (spoke + 0.5) / 4)
        seq.add_block(gx, pp.scale_grad(gz, kz), adc, turn)
        seq.add_block(pp.make_delay(2e-3))
    path = tmp_path / "stack.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    (waves,) = _plan(path)["waves"]
    assert len(waves) == 1
    played = ir.played_blocks(path)
    waved = played["wave"] >= 0
    traced = ir.played_blocks(path, waveforms=True)
    times = np.linspace(0.0, pp.calc_duration(gx) * 1e6, 201)

    def lobe(trapezoid):
        corners = np.cumsum(
            [0.0, trapezoid.rise_time, trapezoid.flat_time, trapezoid.fall_time]
        )
        values = [0.0, trapezoid.amplitude, trapezoid.amplitude, 0.0]
        return np.interp(times, corners * 1e6, values)

    for block, (spoke, kz) in zip(
        np.flatnonzero(waved),
        itertools.product(range(4), (-1.0, -0.5, 0.25, 1.0)),
        strict=True,
    ):
        angle = math.pi * (spoke + 0.5) / 4
        expected = [
            math.cos(angle) * lobe(gx),
            math.sin(angle) * lobe(gx),
            kz * lobe(gz),
        ]
        for axis in range(3):
            start, stop = traced["gradient_span"][block, axis]
            got = np.interp(
                times,
                traced["gradient_time_us"][start:stop],
                traced["gradient_waveform_hz_per_m"][start:stop],
                left=0.0,
                right=0.0,
            )
            np.testing.assert_allclose(
                got, expected[axis], atol=1e-3 * gx.amplitude, err_msg=f"{block} {axis}"
            )
    # Amplitudes are on the wave as the first partition laid it down.
    z = played["gradient_hz_per_m"][waved][:, 2]
    np.testing.assert_allclose(z / z[0], np.tile([1.0, 0.5, -0.25, -1.0], 4), rtol=1e-5)
    assert abs(z[0]) == pytest.approx(abs(gz.amplitude), rel=1e-5)


def test_every_wave_is_held_at_once_where_the_memory_affords_it(radial):
    plan = _plan(radial)
    assert plan["mode"] == "resident"
    assert plan["samples"] == plan["resident_samples"]
    (waves,) = plan["waves"]
    for axis in range(3):
        assert _tiles(waves, axis)
        assert plan["samples"][axis] == sum(
            r["samples"] for r in waves if r["offset"][axis] >= 0
        )
    # Spokes turned about z drive x and y alone.
    assert plan["samples"][2] == 0


def test_waves_that_play_the_same_samples_on_a_board_share_its_memory(tmp_path):
    """Two turns that differ on y alone hold one copy of their common x lobe."""

    def lobe(channel, ends, amplitude):
        return pp.make_extended_trapezoid(
            channel,
            times=np.array([0.0, 1e-3, 2e-3]),
            amplitudes=np.array([*ends, 0.0]) * amplitude,
            system=SYSTEM,
        )

    adc = pp.make_adc(64, duration=1.5e-3, system=SYSTEM)
    pulse = pp.make_block_pulse(math.pi / 12, duration=0.5e-3, system=SYSTEM)
    seq = pp.Sequence(SYSTEM)
    for view in range(6):
        ends = (1.0, 0.5) if view % 2 else (1.0, 0.25)
        seq.add_block(pulse)
        seq.add_block(
            adc, lobe("x", (1.0, 0.5), 2e5), lobe("y", ends, 2e5 * (view + 1) / 6)
        )
        seq.add_block(pp.make_delay(2e-3))
    path = tmp_path / "shared.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    plan = _plan(path)
    (waves,) = plan["waves"]
    assert len(waves) == 2
    assert waves[0]["offset"][0] == waves[1]["offset"][0]
    assert waves[0]["offset"][1] != waves[1]["offset"][1]
    assert plan["samples"][0] == waves[0]["samples"]
    assert plan["samples"][1] == 2 * waves[0]["samples"]


@pytest.mark.parametrize("ring", [2, 3])
def test_waves_that_do_not_fit_at_once_stream_through_a_ring_of_slots_per_position(
    radial, ring
):
    resident = _plan(radial, slots=ring)
    plan = _plan(radial, max(resident["streamed_samples"]), slots=ring)
    assert plan["mode"] == "streamed"
    assert plan["samples"] == plan["streamed_samples"]
    assert all(
        s < r
        for s, r in zip(
            plan["samples"][:2], resident["resident_samples"][:2], strict=True
        )
    )
    slots = [slot for positions in plan["slots"] for each in positions for slot in each]
    for axis in range(3):
        assert _tiles(slots, axis)
    for positions in plan["slots"]:
        for each in positions:
            assert len(each) == ring
            assert len({(slot["samples"], slot["start_us"]) for slot in each}) == 1


def test_a_memory_that_holds_neither_layout_is_refused(radial):
    resident = _plan(radial)
    with pytest.raises(ValueError, match="fit waveform memory"):
        _plan(radial, max(resident["streamed_samples"]) - 1)


def _instances(played, summary):
    """Each segment instance in play order: its segment and its duration, in µs."""
    sizes = [segment["num_blocks"] for segment in summary["segments"]]
    instances, block = [], 0
    while block < played["segment"].size:
        segment = int(played["segment"][block])
        stop = block + sizes[segment]
        instances.append((segment, float(played["duration_us"][block:stop].sum())))
        block = stop
    return instances


def test_each_instance_loads_its_waves_while_the_one_before_it_plays(radial):
    rate, headroom = 0.05, 0.5
    plan = _plan(
        radial,
        max(_plan(radial)["streamed_samples"]),
        load_us_per_sample=rate,
        headroom=headroom,
    )
    assert plan["loading_checked"]

    def loading(segment):
        return rate * sum(
            first["samples"] * sum(offset >= 0 for offset in first["offset"])
            for first, _ in plan["slots"][segment]
        )

    instances = _instances(
        ir.played_blocks(radial), ir.segmentation(radial, SYSTEM, cache_ext=".pseg")
    )
    spare = min(
        headroom * before - loading(segment)
        for (_, before), (segment, _) in itertools.pairwise(instances)
    )
    assert plan["least_spare_us"] == pytest.approx(spare, rel=1e-6)


def test_an_instance_that_cannot_load_while_the_one_before_it_plays_is_refused(
    radial,
):
    fit = _plan(radial)
    with pytest.raises(ValueError, match="cannot be loaded before it starts"):
        _plan(radial, max(fit["streamed_samples"]), load_us_per_sample=1e3)


def _timeline(instances, loading, headroom, ring):
    """The least spare time and where, the loading of each instance after the
    first starting once the instance ``ring - 1`` before it has started and
    the loading before it has ended, up to the first one late."""
    starts = list(itertools.accumulate((d for _, d in instances), initial=0.0))
    loaded, least, where = 0.0, math.inf, None
    for i in range(1, len(instances)):
        earliest = headroom * starts[i - ring + 1] if i >= ring - 1 else 0.0
        loaded = max(loaded, earliest) + loading(instances[i][0])
        spare = headroom * starts[i] - loaded
        if spare < least:
            least, where = spare, i
        if spare < 0.0:
            break
    return least, where


@pytest.mark.parametrize("ring", [2, 3, 4])
@pytest.mark.parametrize("rate", [0.2, 1.0, 3.0])
def test_the_loading_of_a_ring_of_slots_is_held_to_its_timeline(radial, ring, rate):
    headroom = 0.5
    streamed = max(_plan(radial, slots=ring)["streamed_samples"])
    budget = WaveBudget(streamed, RASTER_US, rate, headroom, ring)
    plan = ir.plan_waves(radial, WaveBudget(streamed, RASTER_US, slots=ring))

    def loading(segment):
        return rate * sum(
            ring_of[0]["samples"] * sum(offset >= 0 for offset in ring_of[0]["offset"])
            for ring_of in plan["slots"][segment]
        )

    instances = _instances(
        ir.played_blocks(radial), ir.segmentation(radial, SYSTEM, cache_ext=".pseg")
    )
    least, where = _timeline(instances, loading, headroom, ring)
    if least < 0.0:
        with pytest.raises(ValueError, match=f"ends {-least:.1f} us after it starts"):
            ir.plan_waves(radial, budget)
        return
    checked = ir.plan_waves(radial, budget)
    assert checked["loading_checked"]
    assert checked["least_spare_us"] == pytest.approx(least, rel=1e-6)
    first = sum(
        ir.segmentation(radial, SYSTEM, cache_ext=".pseg")["segments"][segment][
            "num_blocks"
        ]
        for segment, _ in instances[:where]
    )
    assert checked["tightest"] == (0, first)


def test_more_slots_let_the_loading_run_ahead_of_the_playout(radial):
    # The spokes alternate with a delay that plays no wave: two slots load a
    # spoke's waves while the delay before it plays, three from the start of
    # the spoke before.
    streamed = max(_plan(radial, slots=3)["streamed_samples"])
    with pytest.raises(ValueError, match="cannot be loaded before it starts"):
        _plan(radial, streamed, load_us_per_sample=1.0, slots=2)
    assert (
        _plan(radial, streamed, load_us_per_sample=1.0, slots=3)["least_spare_us"] > 0.0
    )


def test_a_resident_layout_is_not_held_to_a_load_rate(radial):
    plan = _plan(radial, load_us_per_sample=1e3)
    assert plan["mode"] == "resident"
    assert not plan["loading_checked"]


def _played_shape(played, block, axis, centres):
    """The wave a block plays on one axis over its amplitude, at ``centres``."""
    start, stop = played["gradient_span"][block, axis]
    amplitude = played["gradient_hz_per_m"][block, axis]
    shape = played["gradient_waveform_hz_per_m"][start:stop] / amplitude
    return np.interp(
        centres, played["gradient_time_us"][start:stop], shape, left=0.0, right=0.0
    )


def test_a_sampled_wave_is_the_played_wave_at_the_raster_centres(radial):
    budget = WaveBudget(LOTS, RASTER_US)
    plan = ir.plan_waves(radial, budget)
    played = ir.played_blocks(radial, waveforms=True)
    rotated = np.flatnonzero(played["wave"] >= 0)
    assert rotated.size
    for block in rotated:
        wave = (int(played["subsequence"][block]), int(played["wave"][block]))
        region = plan["waves"][wave[0]][wave[1]]
        sampled = sample_wave(radial, wave, region, budget)
        centres = region["start_us"] + (np.arange(region["samples"]) + 0.5) * RASTER_US
        for axis in np.flatnonzero(played["gradient_hz_per_m"][block] != 0.0):
            np.testing.assert_allclose(
                sampled[axis], _played_shape(played, block, axis, centres), atol=1e-5
            )


@pytest.mark.parametrize(
    "fields",
    [
        (LOTS, 0.0),
        (LOTS, RASTER_US, 0.0, 0.0),
        (-1, RASTER_US),
        (LOTS, RASTER_US, -1.0),
        (LOTS, RASTER_US, 0.0, 0.5, 1),
    ],
)
def test_a_budget_without_a_raster_headroom_or_ring_or_with_negative_room_is_refused(
    fields,
):
    with pytest.raises(ValueError):
        WaveBudget(*fields)


def test_a_cache_carries_the_layout_of_the_budget_it_was_converted_for(radial):
    budget = WaveBudget(LOTS // 100, RASTER_US, 0.01, 0.25, 3)
    ir.convert(radial, SYSTEM, wave_budget=budget)
    stored = ir.plan_waves(radial)
    assert stored == ir.plan_waves(radial, budget)
    assert stored["budget"] == {
        "max_samples": budget.max_samples,
        "raster_us": budget.raster_us,
        "load_us_per_sample": pytest.approx(budget.load_us_per_sample),
        "headroom": budget.headroom,
        "slots": budget.slots,
    }


def test_a_cache_converted_without_a_budget_holds_every_wave_on_the_file_raster(
    radial,
):
    stored = ir.plan_waves(radial)
    assert stored["mode"] == "resident"
    assert stored["budget"]["raster_us"] == pytest.approx(SYSTEM.grad_raster_time * 1e6)


def test_a_conversion_whose_waves_do_not_fit_its_budget_is_refused(radial):
    with pytest.raises(ValueError, match="fit waveform memory"):
        ir.convert(radial, SYSTEM, wave_budget=WaveBudget(10, RASTER_US))
