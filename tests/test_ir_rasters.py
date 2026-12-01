"""A sequence on its own rasters, played on the system's: shapes resampled once, times refused off them."""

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
    return ir.play(path, waveforms=True)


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


def test_an_rf_pulse_given_at_time_points_plays_on_the_system_raster(tmp_path):
    """A block pulse is two time points; it plays a sample per raster interval."""
    hard = pp.make_block_pulse(math.pi / 2, duration=4e-4, system=SYSTEM)
    played = _converted(tmp_path / "hard.seq", [(hard,)], SYSTEM)

    times, samples = _rf(played, 0)
    raster_us = 1e6 * SYSTEM.rf_raster_time
    np.testing.assert_allclose(times, raster_us * (np.arange(200) + 0.5))
    np.testing.assert_allclose(np.abs(samples), np.abs(hard.signal[0]), rtol=1e-6)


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
    ids=["corner", "rf-delay", "block-duration", "adc-delay"],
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
    assert named in ir.check(path, SYSTEM)


def test_a_raster_that_is_not_a_whole_ratio_of_the_systems_is_refused(tmp_path):
    design = _design(grad_raster_time=6e-6, block_duration_raster=12e-6)
    seq = pp.Sequence(design)
    seq.add_block(pp.make_trapezoid("x", area=100.0, system=design))
    path = tmp_path / "ratio.seq"
    seq.write(str(path))

    with pytest.raises(ValueError, match="gradient raster of 6 us is neither"):
        ir.convert(path, SYSTEM)
