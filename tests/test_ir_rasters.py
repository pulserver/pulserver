"""A sequence on its own rasters, played on the system's: samples resampled once, corners kept, times refused off them."""

import math

import numpy as np
import pypulseqpp as pp
import pytest

from pulserver import ir

LIMITS = {
    "max_grad": 40.0,
    "grad_unit": "mT/m",
    "max_slew": 150.0,
    "slew_unit": "T/m/s",
    "B0": 3.0,
}
SYSTEM = pp.Opts(
    **LIMITS,
    rf_raster_time=2e-6,
    grad_raster_time=4e-6,
    adc_raster_time=2e-6,
    block_duration_raster=4e-6,
)
#: Largest difference from a twin designed on the system's raster, over the
#: peak: the second-order error of joining samples by straight lines.
SHAPE_TOLERANCE = 2e-3
#: Largest relative change of a flip angle or a gradient area.
INTEGRAL_TOLERANCE = 1e-3


def _design(**rasters):
    """The system's limits on the rasters given, the system's elsewhere."""
    return pp.Opts(
        **LIMITS,
        **{
            "rf_raster_time": SYSTEM.rf_raster_time,
            "grad_raster_time": SYSTEM.grad_raster_time,
            "adc_raster_time": SYSTEM.adc_raster_time,
            "block_duration_raster": SYSTEM.block_duration_raster,
            **rasters,
        },
    )


def _converted(path, blocks, design):
    seq = pp.Sequence(design)
    for events in blocks:
        seq.add_block(*events)
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return ir.played_blocks(path, waveforms=True)


def _rf(played, block):
    start, stop = played["rf_span"][block]
    return played["rf_time_us"][start:stop], played["rf_waveform_hz"][start:stop]


def _gradient(played, block, axis=0):
    start, stop = played["gradient_span"][block, axis]
    return (
        played["gradient_time_us"][start:stop].astype(float),
        played["gradient_waveform_hz_per_m"][start:stop].astype(float),
    )


def _sinc(design):
    return pp.make_sinc_pulse(
        math.pi / 6, duration=2e-3, time_bw_product=4, use="excitation", system=design
    )


def test_an_rf_pulse_on_a_finer_raster_plays_as_its_twin_on_the_system_raster(
    tmp_path,
):
    fine = _design(rf_raster_time=1e-6, block_duration_raster=1e-6)
    played = _converted(tmp_path / "fine.seq", [(_sinc(fine),)], fine)
    twin = _converted(tmp_path / "twin.seq", [(_sinc(SYSTEM),)], SYSTEM)

    times, samples = _rf(played, 0)
    twin_times, twin_samples = _rf(twin, 0)
    peak = np.abs(twin_samples).max()
    np.testing.assert_allclose(times, twin_times)
    np.testing.assert_allclose(samples, twin_samples, atol=SHAPE_TOLERANCE * peak)
    flip = 2 * math.pi * abs(samples.sum()) * SYSTEM.rf_raster_time
    assert flip == pytest.approx(math.pi / 6, rel=INTEGRAL_TOLERANCE)


def test_a_ptx_pulse_sampled_on_a_finer_raster_plays_as_its_twin_on_the_system_raster(
    tmp_path,
):
    """Its time shape places a sample at the centre of each raster interval: it is sampled, not given by corners."""
    fine = _design(rf_raster_time=1e-6, block_duration_raster=1e-6)

    def ptx(design):
        envelope = _sinc(design).signal
        return pp.make_ptx_pulse(
            np.stack([envelope, 0.5 * envelope * np.exp(0.3j)]),
            dwell=design.rf_raster_time,
            system=design,
        )

    played = _converted(tmp_path / "fine.seq", [(ptx(fine),)], fine)
    twin = _converted(tmp_path / "twin.seq", [(ptx(SYSTEM),)], SYSTEM)

    times, samples = _rf(played, 0)
    twin_times, twin_samples = _rf(twin, 0)
    np.testing.assert_allclose(times, twin_times)
    np.testing.assert_allclose(
        samples, twin_samples, atol=SHAPE_TOLERANCE * np.abs(twin_samples).max()
    )


def _trapezoid_rf(design, flip=math.pi / 6, channels=1):
    """A pulse given by four corners: 100 us ramps either side of a 200 us plateau."""
    corners = np.array([0.0, 1e-4, 3e-4, 4e-4])
    plateau = flip / (2 * math.pi * 3e-4)
    if channels == 1:
        pulse = pp.make_block_pulse(flip, duration=4e-4, system=design)
    else:
        pulse = pp.make_ptx_pulse(np.ones((channels, 4), complex), system=design)
    weights = np.linspace(1.0, 0.5, channels) * np.exp(0.3j * np.arange(channels))
    pulse.signal = np.outer(weights, plateau * np.array([0, 1, 1, 0])).ravel()
    pulse.t = np.tile(corners, channels)
    pulse.shape_dur = corners[-1]
    pulse.center = 2e-4
    return pulse


@pytest.mark.parametrize(
    "pulse",
    [
        lambda design: pp.make_block_pulse(math.pi / 2, duration=4e-4, system=design),
        _trapezoid_rf,
        lambda design: _trapezoid_rf(design, channels=2),
    ],
    ids=["block", "trapezoid", "ptx-trapezoid"],
)
def test_an_rf_pulse_given_at_time_points_keeps_its_corners_on_the_system_raster(
    pulse, tmp_path
):
    """A pulse given at time points plays straight lines between them, one per pair of corners.

    Designed on a finer raster, its corners are kept, each counted in the
    system's raster, and so are its flip angle and the area of its line;
    the channels of a pTx pulse follow one another over the one time base.
    """
    design = _design(rf_raster_time=1e-6)
    designed = pulse(design)
    channels = max(1, len(designed.t) // len(np.unique(designed.t)))
    path = tmp_path / "corners.seq"
    played = _converted(path, [(designed,)], design)

    times, samples = _rf(played, 0)
    np.testing.assert_allclose(times, 1e6 * designed.t, atol=1e-6)
    np.testing.assert_allclose(samples, designed.signal, rtol=1e-6)
    corners = 1e-6 * times.reshape(channels, -1)[0]
    area = np.trapezoid(samples.reshape(channels, -1), corners, axis=1)
    expected = np.trapezoid(
        designed.signal.reshape(channels, -1), designed.t[: corners.size]
    )
    np.testing.assert_allclose(area, expected, rtol=INTEGRAL_TOLERANCE)
    (entry,) = ir.segmentation(path, SYSTEM, cache_ext=".pseg")["subsequences"][0]["rf"]
    (flip,) = pp.io.read(str(path)).rf_flip_angles()
    assert entry["flip_angle_deg"] == pytest.approx(flip)
    if channels == 1:
        played_flip = math.degrees(2 * math.pi * abs(area[0]))
        assert played_flip == pytest.approx(flip, rel=INTEGRAL_TOLERANCE)


def _lobe(design, duration=8e-4, peak_hz_per_m=4e5):
    """A sine-squared lobe sampled at the centres of ``design``'s gradient raster."""
    raster = design.grad_raster_time
    centres = (np.arange(round(duration / raster)) + 0.5) * raster
    waveform = peak_hz_per_m * np.sin(np.pi * centres / duration) ** 2
    return pp.make_arbitrary_grad("x", waveform, first=0.0, last=0.0, system=design)


@pytest.mark.parametrize("raster_us", [1, 2, 8])
def test_a_gradient_on_any_whole_ratio_raster_plays_as_its_twin_on_the_system_raster(
    raster_us, tmp_path
):
    raster = raster_us * 1e-6
    design = _design(grad_raster_time=raster, block_duration_raster=raster)
    played = _converted(tmp_path / "lobe.seq", [(_lobe(design),)], design)
    twin = _converted(tmp_path / "twin.seq", [(_lobe(SYSTEM),)], SYSTEM)

    times, samples = _gradient(played, 0)
    twin_times, twin_samples = _gradient(twin, 0)
    np.testing.assert_allclose(times, twin_times)
    np.testing.assert_allclose(
        samples, twin_samples, atol=SHAPE_TOLERANCE * twin_samples.max()
    )
    # The area the scanner plays: straight lines between the raster centres,
    # held half a raster at each end.
    area = samples.sum() * SYSTEM.grad_raster_time
    assert area == pytest.approx(0.5 * 4e5 * 8e-4, rel=INTEGRAL_TOLERANCE)


def _off_corner(design):
    """A trapezoid pulse whose first ramp ends 1 us past the system's raster."""
    pulse = _trapezoid_rf(design)
    pulse.t = np.array([0.0, 1.01e-4, 3e-4, 4e-4])
    return pulse


@pytest.mark.parametrize(
    ("blocks", "named"),
    [
        (
            lambda design: [
                (
                    pp.make_trapezoid(
                        "x",
                        amplitude=1e4,
                        rise_time=6e-6,
                        flat_time=2e-4,
                        system=design,
                    ),
                )
            ],
            "block 1: gradient event 1: its rise time is 6 us, off the system's 4 us "
            "gradient raster",
        ),
        (
            lambda design: [
                (pp.make_delay(1e-3),),
                (pp.make_block_pulse(0.1, duration=2e-4, delay=1e-6, system=design),),
            ],
            "block 2: RF event 1 starts at 1 us, off the system's 2 us RF raster",
        ),
        (
            lambda design: [
                (pp.make_delay(1e-3),),
                (_off_corner(design),),
            ],
            "block 2: RF event 1 has a corner at 101 us, off the system's 2 us RF "
            "raster",
        ),
        (
            lambda design: [(pp.make_delay(1.002e-3),)],
            "block 1: its duration is 1002 us, off the system's 4 us block duration "
            "raster",
        ),
        (
            lambda design: [
                (
                    pp.make_adc(64, dwell=1e-5, delay=1e-6, system=design),
                    pp.make_delay(1e-3),
                ),
            ],
            "block 1: ADC event 1 starts at 1 us, off the system's 2 us ADC raster",
        ),
    ],
    ids=["corner", "rf-delay", "rf-corner", "block-duration", "adc-delay"],
)
def test_a_time_off_the_system_raster_is_refused_naming_its_block(
    blocks, named, tmp_path
):
    design = _design(
        rf_raster_time=1e-6,
        grad_raster_time=2e-6,
        adc_raster_time=1e-6,
        block_duration_raster=2e-6,
    )
    seq = pp.Sequence(design)
    for events in blocks(design):
        seq.add_block(*events)
    path = tmp_path / "off.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match=named):
        ir.convert(path, SYSTEM)
    assert named in ir.check_limits(path, SYSTEM)


def test_a_raster_that_is_not_a_whole_ratio_of_the_systems_is_refused(tmp_path):
    design = _design(grad_raster_time=6e-6, block_duration_raster=12e-6)
    seq = pp.Sequence(design)
    seq.add_block(pp.make_trapezoid("x", area=100.0, system=design))
    path = tmp_path / "ratio.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="gradient raster of 6 us is neither"):
        ir.convert(path, SYSTEM)
