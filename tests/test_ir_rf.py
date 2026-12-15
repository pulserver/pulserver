"""The spectral statistics of each RF definition, as the IR cache carries them."""

import subprocess

import numpy as np
import pypulseqpp as pp
import pytest
from conftest import LABELS, VENDOR

from pulserver.ir import convert, played_blocks, segmentation
from pulserver.ir._source import played_rf

SYSTEM = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")


def _pulses():
    sinc = pp.make_sinc_pulse(
        np.pi / 6, duration=2e-3, time_bw_product=4, system=SYSTEM
    )
    sms, _, _ = pp.make_sms_pulse(sinc, 3, 5000.0)
    hard = pp.make_block_pulse(np.pi / 2, duration=1e-3, system=SYSTEM)
    return sinc, sms, hard


def _written(tmp_path, pulses, repetitions=2):
    seq = pp.Sequence(SYSTEM)
    for _ in range(repetitions):
        for pulse in pulses:
            seq.add_block(pulse)
            seq.add_block(pp.make_delay(5e-3))
    path = tmp_path / "rf.seq"
    seq.write(path)
    return path


def _expected(pulse):
    measured = pp.calc_rf_bandwidth(pulse, dt=SYSTEM.rf_raster_time, compat=False)
    return (
        measured.bandwidth,
        measured.num_bands,
        list(measured.band_offsets),
        float(measured.band_bandwidths.max()),
    )


def _reported(entry):
    return (
        entry["bandwidth_hz"],
        entry["num_bands"],
        entry["band_freq_offsets_hz"],
        entry["band_bandwidth_hz"],
    )


def _assert_same(reported, expected):
    assert len(reported) == len(expected)
    for (bw, bands, offsets, widest), (e_bw, e_bands, e_offsets, e_widest) in zip(
        sorted(reported), sorted(expected), strict=True
    ):
        assert bw == pytest.approx(e_bw, rel=1e-5)
        assert bands == e_bands
        np.testing.assert_allclose(offsets, e_offsets, atol=1e-2)
        assert widest == pytest.approx(e_widest, rel=1e-5)


@pytest.mark.parametrize("from_cache", [False, True], ids=["chain", "cache"])
def test_each_rf_definition_carries_the_spectrum_pypulseqpp_measures(
    tmp_path, from_cache
):
    pulses = _pulses()
    path = _written(tmp_path, pulses)
    if from_cache:
        convert(path, SYSTEM)
    report = segmentation(path, SYSTEM, cache_ext=".pseg" if from_cache else None)

    (unit,) = report["subsequences"]
    _assert_same([_reported(e) for e in unit["rf"]], [_expected(p) for p in pulses])


def test_a_multiband_pulse_is_cached_with_each_band_and_the_width_of_one(tmp_path):
    sinc, sms, _ = _pulses()
    report = segmentation(_written(tmp_path, [sms]), SYSTEM)

    (entry,) = report["subsequences"][0]["rf"]

    assert entry["num_bands"] == 3
    np.testing.assert_allclose(entry["band_freq_offsets_hz"], [-5000, 0, 5000], atol=10)
    assert entry["band_bandwidth_hz"] == pytest.approx(
        pp.calc_rf_bandwidth(sinc), rel=0.02
    )
    assert entry["bandwidth_hz"] > 2 * 5000


def test_amplitude_and_frequency_offset_leave_a_definitions_spectrum_alone(tmp_path):
    sinc, _, _ = _pulses()
    scaled = pp.make_sinc_pulse(
        np.pi / 3, duration=2e-3, time_bw_product=4, system=SYSTEM, freq_offset=800.0
    )
    report = segmentation(_written(tmp_path, [sinc, scaled]), SYSTEM)

    bandwidths = {round(e["bandwidth_hz"], 3) for e in report["subsequences"][0]["rf"]}

    assert bandwidths == {round(pp.calc_rf_bandwidth(sinc), 3)}


@pytest.mark.parametrize("channels", [1, 2, 3])
def test_a_dynamic_ptx_pulse_is_cached_with_as_many_channels_as_it_drives(
    tmp_path, channels
):
    samples = np.hanning(100) * 200.0
    signal = np.stack([samples * np.exp(0.3j * channel) for channel in range(channels)])
    pulse = pp.make_ptx_pulse(signal, dwell=1e-5, system=SYSTEM, use="excitation")
    path = _written(tmp_path, [pulse])
    convert(path, SYSTEM)
    played = played_blocks(path)
    assert set(played["rf_channels"][played["rf_amp_hz"] != 0]) == {channels}


@pytest.mark.parametrize("from_cache", [False, True], ids=["chain", "cache"])
def test_each_rf_definition_carries_the_flip_angle_pypulseqpp_gives_it(
    tmp_path, from_cache
):
    path = _written(tmp_path, _pulses())
    if from_cache:
        convert(path, SYSTEM)
    report = segmentation(path, SYSTEM, cache_ext=".pseg" if from_cache else None)
    reported = [entry["flip_angle_deg"] for entry in report["subsequences"][0]["rf"]]
    expected = sorted(set(pp.io.read(path).rf_flip_angles()))
    assert sorted(reported) == pytest.approx(expected, rel=1e-5)


def test_a_dynamic_ptx_pulse_flips_by_the_coherent_sum_of_its_channels(tmp_path):
    """Channels played in antiphase cancel: the flip is not the root sum of squares."""
    samples = np.hanning(100) * 200.0
    signal = np.stack([samples, -samples]).astype(complex)
    pulse = pp.make_ptx_pulse(signal, dwell=1e-5, system=SYSTEM, use="excitation")
    path = _written(tmp_path, [pulse])
    (entry,) = segmentation(path, SYSTEM)["subsequences"][0]["rf"]
    assert entry["flip_angle_deg"] == pytest.approx(0.0, abs=1e-6)


def test_an_unlabelled_pulse_is_cached_with_the_use_pypulseqpp_detects(tmp_path):
    """Past 90 degrees pypulseqpp calls it refocusing, where the cache alone would not."""
    pulse = pp.make_block_pulse(np.deg2rad(120.0), duration=1e-3, system=SYSTEM)
    path = _written(tmp_path, [pulse], repetitions=1)
    assert pp.io.read(path).libraries().rf_use == ("undefined",)
    convert(path, SYSTEM)
    played = played_blocks(path)
    assert set(played["rf_use"][played["rf_amp_hz"] != 0]) == {2}


def _b1sq_integral(pulse):
    """pypulseqpp's energy of a pulse over its peak power, in s."""
    energy, peak, _ = pp.calc_rf_power(pulse, dt=SYSTEM.rf_raster_time)
    return energy / peak


@pytest.mark.parametrize("from_cache", [False, True], ids=["chain", "cache"])
def test_each_rf_definition_carries_the_energy_pypulseqpp_measures(
    tmp_path, from_cache
):
    pulses = _pulses()
    path = _written(tmp_path, pulses)
    if from_cache:
        convert(path, SYSTEM)
    report = segmentation(path, SYSTEM, cache_ext=".pseg" if from_cache else None)
    reported = sorted(e["b1sq_integral_s"] for e in report["subsequences"][0]["rf"])
    expected = sorted(_b1sq_integral(pulse) for pulse in pulses)
    assert reported == pytest.approx(expected, rel=1e-5)


def test_a_hard_pulse_at_unit_peak_integrates_to_its_duration(tmp_path):
    _, _, hard = _pulses()
    (entry,) = segmentation(_written(tmp_path, [hard]), SYSTEM)["subsequences"][0]["rf"]
    assert entry["b1sq_integral_s"] == pytest.approx(1e-3, rel=1e-6)


def test_a_dynamic_ptx_pulse_integrates_the_power_of_every_channel(tmp_path):
    envelope = np.hanning(100) * 200.0
    signal = np.stack([envelope, 0.5 * envelope * np.exp(0.3j)])
    pulse = pp.make_ptx_pulse(signal, dwell=1e-5, system=SYSTEM, use="excitation")
    (entry,) = segmentation(_written(tmp_path, [pulse]), SYSTEM)["subsequences"][0][
        "rf"
    ]
    assert entry["b1sq_integral_s"] == pytest.approx(_b1sq_integral(pulse), rel=1e-5)


def test_a_zero_flip_pulse_converts_with_no_energy_and_the_fallback_bandwidth(tmp_path):
    """A 0 degree pulse has no spectrum to measure; the IR gives it 3.12 over its duration."""
    sinc, _, _ = _pulses()
    zero = pp.make_sinc_pulse(0.0, duration=2e-3, time_bw_product=4, system=SYSTEM)
    path = _written(tmp_path, [zero, sinc])
    convert(path, SYSTEM)
    report = segmentation(path, SYSTEM, cache_ext=".pseg")
    silent, played = sorted(
        report["subsequences"][0]["rf"], key=lambda entry: entry["b1sq_integral_s"]
    )
    assert silent["b1sq_integral_s"] == 0.0
    assert silent["bandwidth_hz"] == pytest.approx(3.12 / 2e-3, rel=1e-6)
    assert played["b1sq_integral_s"] == pytest.approx(_b1sq_integral(sinc), rel=1e-5)


def test_the_definitions_a_design_states_are_the_ones_a_scanner_reads(
    tmp_path, scanner_build
):
    """A pulse is named by one number on both sides, or it is costed as another pulse.

    ``played_rf`` and ``Sequence.rf_instances`` number the definitions of a
    sequence; the scanner reads them out of that design's cache. The numberings
    are arrived at independently, in different languages.
    """
    sinc, _, hard = _pulses()
    half = pp.make_sinc_pulse(
        np.pi / 12, duration=2e-3, time_bw_product=4, system=SYSTEM
    )
    path = _written(tmp_path, [sinc, half, hard])
    cache = convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    reader = scanner_build(tmp_path, "read_rf_definitions.c", "read_rf_definitions")

    printed = subprocess.run(
        [str(reader), str(cache), str(path.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    read = [
        (int(parts[1]), float(parts[2]))
        for parts in (line.split() for line in printed.splitlines())
        if parts[0] == "rf"
    ]
    sequence = pp.io.read(path)
    stated = played_rf(sequence)

    assert read, "the canonical repetition plays no RF"
    # The sinc and the half-angle sinc share a definition; the hard pulse does
    # not, so a numbering that collapsed or split them would differ here.
    assert len({definition for definition, _ in stated}) == 2
    assert sequence.rf_instances().definition.tolist() == [0, 0, 1, 0, 0, 1]
    for definition, angle in read:
        assert any(
            definition == named and angle == pytest.approx(stated_angle, rel=1e-3)
            for named, stated_angle in stated
        ), f"the scanner reads ({definition}, {angle}) which no design states"


@pytest.mark.parametrize(
    ("dwell_rasters", "samples"),
    [(1, 100), (2, 199)],
    ids=["on-raster", "twice-raster"],
)
def test_a_ptx_pulse_reads_as_uniform_on_the_rf_raster_whatever_its_dwell(
    dwell_rasters, samples, tmp_path, scanner_build
):
    """A scanner plays a uniform RF as one waveform, so a sampled pulse is resampled onto its raster.

    A pTx pulse states its sample times, the centres of its dwell periods,
    which make it a sampled pulse and not one given by corners. It is cached
    on the RF raster over the span pypulseqpp counts for it: its last sample
    time rounded up onto the raster.
    """
    dwell = dwell_rasters * SYSTEM.rf_raster_time
    envelope = np.hanning(100) * 200.0
    signal = np.stack([envelope, 0.5 * envelope * np.exp(0.3j)])
    pulse = pp.make_ptx_pulse(signal, dwell=dwell, system=SYSTEM, use="excitation")
    sinc, _, _ = _pulses()
    path = _written(tmp_path, [pulse, sinc])
    cache = convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    reader = scanner_build(tmp_path, "read_rf_timing.c", "read_rf_timing")

    printed = subprocess.run(
        [str(reader), str(cache), str(path.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    read = {
        int(parts[4]): int(parts[3])
        for parts in (line.split() for line in printed.splitlines())
        if parts[0] == "rf"
    }

    assert read == {samples: 1, len(sinc.signal): 1}


def _ptx(channel):
    """A two-channel pulse led by ``channel``, the other at a third of it."""
    signal = np.tile(np.hanning(100) * 200.0 / 3.0, (2, 1)).astype(complex)
    signal[channel] *= 3.0 * np.exp(0.3j)
    return pp.make_ptx_pulse(
        signal, dwell=SYSTEM.rf_raster_time, system=SYSTEM, use="excitation"
    )


def test_repetitions_playing_different_ptx_pulses_are_costed_as_one_hyper_tr(
    tmp_path, scanner_build
):
    """The channel pattern decides local SAR, so no shot stands for one that drives other channels.

    Shot by shot the two pulses match in timing; the repetition holds both,
    and the subsequence's RF is costed over both pulses.
    """
    first, second = _ptx(0), _ptx(1)
    path = _written(tmp_path, [first, second], repetitions=3)
    cache = convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    reader = scanner_build(tmp_path, "read_rf_definitions.c", "read_rf_definitions")

    printed = subprocess.run(
        [str(reader), str(cache), str(path.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    costed = [
        int(parts[1])
        for parts in (line.split() for line in printed.splitlines())
        if parts[0] == "rf"
    ]

    assert pp.io.read(path).repetition() == (4, 1)
    assert sorted(costed) == sorted({d for d, _ in played_rf(pp.io.read(path))})
    assert len(costed) == 2


def test_ptx_pulses_interleaved_within_the_repetition_are_accepted(tmp_path):
    first, second = _ptx(0), _ptx(1)
    path = _written(tmp_path, [first, second], repetitions=3)

    assert convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    ).exists()


def test_a_varying_pulse_is_costed_as_the_repetition_that_plays_the_strongest(
    tmp_path, scanner_build
):
    """The RF of a subsequence is costed from the pulses of its worst-B1rms repetition.

    The repetitions here differ in their pulse, not in its amplitude: costed
    from the first, the scan would be costed as a 10 degree hard pulse while
    it also plays a 30 degree sinc.
    """
    hard = pp.make_block_pulse(
        np.pi / 18, duration=2e-3, system=SYSTEM, use="excitation"
    )
    sinc = pp.make_sinc_pulse(
        np.pi / 6, duration=2e-3, time_bw_product=4, system=SYSTEM, use="excitation"
    )
    path = _written(tmp_path, [hard, hard, sinc, sinc], repetitions=1)
    cache = convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    reader = scanner_build(tmp_path, "read_rf_definitions.c", "read_rf_definitions")

    printed = subprocess.run(
        [str(reader), str(cache), str(path.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    read = [
        (int(parts[1]), float(parts[2]))
        for parts in (line.split() for line in printed.splitlines())
        if parts[0] == "rf"
    ]
    stated = dict(played_rf(pp.io.read(path)))

    assert len(read) == 1
    ((definition, angle),) = read
    assert definition == max(stated, key=stated.get)
    assert angle == pytest.approx(30.0, rel=1e-3)


def test_a_periodic_scan_is_costed_as_its_worst_repetition_instance(
    tmp_path, scanner_build
):
    """The averaging span of a periodic scan is one repetition, at the angles of
    the repetition of most RF energy, not of the first one."""
    pulses = [
        pp.make_block_pulse(np.pi * angle / 180, duration=2e-3, system=SYSTEM)
        for angle in (10, 20, 40, 20)
    ]
    path = _written(tmp_path, pulses, repetitions=500)
    cache = convert(
        path, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    reader = scanner_build(tmp_path, "read_rf_definitions.c", "read_rf_definitions")
    printed = subprocess.run(
        [str(reader), str(cache), str(path.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    angles = [float(line.split()[2]) for line in printed.splitlines()]
    window = segmentation(path, SYSTEM)["subsequences"][0]["rf_window"]

    assert angles == [pytest.approx(40.0, rel=1e-3)]
    assert (window["plays"], window["counts"]) == (1, [1])
    assert window["span_us"] == pytest.approx(7000.0)
