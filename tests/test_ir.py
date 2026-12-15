import copy
import re
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest
from _synthetic import write_swept_spokes
from conftest import LABELS, VENDOR
from pypulseqpp import sequences

from pulserver import ir
from pulserver.ir import chain_files, convert, segmentation
from pulserver.ir._checks import SarRatio, SplLevels
from pulserver.ir._convert import cache_path, prescribe
from pulserver.ir._waves import gradient_stretch, heaviest_repetitions, sample_wave
from pulserver.mrd._sequence import read_chain

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "sequences"
C_SOURCES = ROOT / "src" / "c"
CONTINUATIONS = {
    match.decode()
    for path in FIXTURES.glob("*.seq")
    for match in re.findall(rb"^NextSequence\s+(\S+)", path.read_bytes(), re.MULTILINE)
}
SEQUENCES = sorted(
    path.name for path in FIXTURES.iterdir() if path.name not in CONTINUATIONS
)
# The limits the library's C cache tests convert these fixtures under.
SYSTEM = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=170.0,
    slew_unit="T/m/s",
    B0=3.0,
    rf_raster_time=1e-6,
    grad_raster_time=1e-5,
    adc_raster_time=1e-7,
    block_duration_raster=1e-5,
)
# The PULSEG_RF_USE_* code of each RF use pypulseqpp tags.
RF_USES = {
    "excitation": 1,
    "refocusing": 2,
    "inversion": 3,
    "saturation": 4,
    "preparation": 5,
    "other": 6,
}


def _copy(name, directory):
    """Copy the fixture folder, so a chain's continuation files come along."""
    shutil.copytree(FIXTURES, directory, dirs_exist_ok=True)
    return directory / name


@pytest.mark.parametrize("name", SEQUENCES)
def test_a_converted_cache_reads_back_as_the_sequence_it_came_from(name, tmp_path):
    seq = _copy(name, tmp_path)
    assert convert(seq, SYSTEM) == cache_path(seq)
    assert segmentation(seq, SYSTEM, cache_ext=".pseg") == segmentation(seq, SYSTEM)


def _designed(seq_path):
    """Each block of a chain as its files state it, in the units the scanner plays."""
    rows = []
    for subsequence, (_, sequence) in enumerate(read_chain(seq_path)):
        for index in range(1, len(sequence) + 1):
            block = sequence.get_block(index)
            rf, adc = block.rf, block.adc
            rf_offsets = _absolute(rf)
            adc_offsets = _absolute(adc)
            gradients = [getattr(block, f"g{axis}") for axis in "xyz"]
            rows.append(
                {
                    "subsequence": subsequence,
                    "duration_us": round(sequence.block_durations[index] * 1e6),
                    "rf_amp_hz": 0.0 if rf is None else np.abs(rf.signal).max(),
                    "rf_freq_hz": rf_offsets[0],
                    "rf_phase_rad": rf_offsets[1],
                    "rf_use": 0 if rf is None else RF_USES[rf.use],
                    "rf_delay_us": 0 if rf is None else round(rf.delay * 1e6),
                    "gradient_hz_per_m": [
                        0.0 if g is None else g.amplitude for g in gradients
                    ],
                    "rotation": _matrix(block.rotation),
                    "adc": adc is not None,
                    "adc_freq_hz": adc_offsets[0],
                    "adc_phase_rad": adc_offsets[1],
                    "adc_delay_us": 0 if adc is None else round(adc.delay * 1e6),
                    "adc_dwell_ns": 0 if adc is None else round(adc.dwell * 1e9),
                    "adc_samples": 0 if adc is None else int(adc.num_samples),
                }
            )
    return {key: np.array([row[key] for row in rows]) for key in rows[0]}


def _absolute(event):
    """An event's frequency and phase offsets at the scanner's field; zero without one."""
    if event is None:
        return 0.0, 0.0
    return pp.calc_absolute_offsets(event, system=SYSTEM)


def _matrix(rotation):
    if rotation is None:
        return np.eye(3)
    w, x, y, z = np.asarray(rotation.quaternion) / np.linalg.norm(rotation.quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def _played_as_designed(seq):
    played, designed = ir.played_blocks(seq), _designed(seq)
    assert played["subsequence"].tolist() == designed["subsequence"].tolist()
    assert played["duration_us"].tolist() == designed["duration_us"].tolist()
    assert played["adc"].astype(bool).tolist() == designed["adc"].tolist()
    for key in ("rf_use", "rf_delay_us", "adc_delay_us", "adc_dwell_ns", "adc_samples"):
        assert played[key].tolist() == designed[key].tolist(), key
    for key in ("rf_amp_hz", "rf_freq_hz", "adc_freq_hz"):
        np.testing.assert_allclose(
            played[key], designed[key], rtol=1e-6, atol=1e-6, err_msg=key
        )
    for key in ("rf_phase_rad", "adc_phase_rad"):
        wrapped = np.angle(np.exp(1j * (played[key] - designed[key])))
        np.testing.assert_allclose(wrapped, 0.0, atol=1e-6, err_msg=key)
    # A block turned by its rotation plays a wave; every other plays its events.
    driven = np.abs(designed["gradient_hz_per_m"]).max(axis=1) > 0.0
    turned = np.abs(designed["rotation"] - np.eye(3)).max(axis=(1, 2)) > 1e-6
    assert (played["wave"] >= 0)[driven & turned].all()
    unturned = played["wave"] < 0
    np.testing.assert_allclose(
        played["gradient_hz_per_m"][unturned],
        designed["gradient_hz_per_m"][unturned],
        rtol=1e-6,
        atol=1e-6,
    )


@pytest.mark.parametrize("name", SEQUENCES)
def test_the_scanner_plays_every_block_as_its_file_designs_it(name, tmp_path):
    seq = _copy(name, tmp_path)
    convert(seq, SYSTEM)
    _played_as_designed(seq)


def _played_gradient(played, block, axis):
    """One axis of a played block: point times from its start, in s, and values."""
    start, stop = played["gradient_span"][block, axis]
    times = 1e-6 * played["gradient_time_us"][start:stop].astype(float)
    return times, played["gradient_waveform_hz_per_m"][start:stop].astype(float)


def test_a_rotated_block_plays_its_gradients_turned_by_its_rotation(tmp_path):
    seq = _copy("zte_3d.seq", tmp_path)
    convert(seq, SYSTEM)
    played = ir.played_blocks(seq, waveforms=True)
    _, sequence = read_chain(seq)[0]
    rotated = np.flatnonzero(played["wave"] >= 0)
    assert rotated.size
    for block in rotated:
        turned = sequence.get_gradients(block_range=(block + 1, block + 1))
        scale = np.abs(played["gradient_hz_per_m"][block]).max()
        for axis, spline in enumerate(turned):
            times, values = _played_gradient(played, block, axis)
            expected = np.zeros_like(times) if spline is None else spline(times)
            np.testing.assert_allclose(values, expected, atol=1e-4 * scale)


def _turned_on_the_raster(path, factor):
    """A lobe on the gradient raster beside a trapezoid, rotated; then both times ``factor``."""
    lobe = 2e5 * np.sin(np.pi * (np.arange(40) + 0.5) / 40)
    arbitrary = pp.make_arbitrary_grad("x", lobe, first=0.0, last=0.0, system=SYSTEM)
    trapezoid = pp.make_trapezoid(
        "y", amplitude=1e5, rise_time=1e-4, flat_time=2e-4, system=SYSTEM
    )
    rotation = pp.make_rotation(np.pi / 6)
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(arbitrary, trapezoid, rotation)
    sequence.add_block(
        pp.scale_grad(arbitrary, factor), pp.scale_grad(trapezoid, factor), rotation
    )
    sequence.write(path)
    return lobe, trapezoid, rotation


def test_a_rotated_wave_on_the_raster_keeps_the_area_of_the_gradients_it_turns(
    tmp_path,
):
    seq = tmp_path / "turned.seq"
    lobe, trapezoid, _ = _turned_on_the_raster(seq, 1.0)
    convert(seq, SYSTEM)
    played = ir.played_blocks(seq, waveforms=True)
    _, sequence = read_chain(seq)[0]
    angle = np.pi / 6
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    designed = turn @ [lobe.sum() * SYSTEM.grad_raster_time, trapezoid.area]
    turned = sequence.get_gradients(block_range=(1, 1))
    for axis in range(2):
        times, values = _played_gradient(played, 0, axis)
        np.testing.assert_allclose(
            np.trapezoid(values, times), designed[axis], rtol=1e-5
        )
        # The raster centres, between the two held edges, lie on the design.
        np.testing.assert_allclose(
            values[1:-1], turned[axis](times[1:-1]), rtol=1e-5, atol=1.0
        )


@pytest.mark.parametrize("factor", [0.5, -0.5])
def test_rotated_blocks_in_one_proportion_share_a_wave_at_their_own_amplitude(
    factor, tmp_path
):
    seq = tmp_path / "turned.seq"
    _turned_on_the_raster(seq, factor)
    convert(seq, SYSTEM)
    played = ir.played_blocks(seq)
    assert played["wave"].tolist() == [0, 0]
    np.testing.assert_allclose(
        played["gradient_hz_per_m"][1],
        factor * played["gradient_hz_per_m"][0],
        rtol=1e-5,
    )


def test_a_binary_file_segments_into_the_scan_its_text_does(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    binary = tmp_path / "gre_2d_3sl.bin"
    sequence = pp.Sequence()
    sequence.read(seq)
    sequence.write_binary(binary)
    assert segmentation(binary, SYSTEM) == segmentation(seq, SYSTEM)


def test_the_chain_lists_every_file_in_play_order(tmp_path):
    seq = _copy("dedup_gre_pair.seq", tmp_path)
    assert [p.name for p in chain_files(seq)] == [
        "dedup_gre_pair.seq",
        "dedup_gre_pair_b.seq",
    ]


def test_the_cache_is_named_by_the_extension_it_was_given(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    assert convert(seq, SYSTEM, cache_ext=".cache") == tmp_path / "gre_2d_3sl.cache"
    assert not (tmp_path / "gre_2d_3sl.pseg").exists()


def test_the_cache_header_carries_the_vendor_and_file_size_it_was_given(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    header = convert(seq, SYSTEM, vendor=VENDOR).read_bytes()[:24]
    _marker, _major, _minor, _revision, vendor, size = struct.unpack("<6i", header)
    assert (vendor, size) == (VENDOR, seq.stat().st_size)


def test_a_reader_built_for_another_vendor_refuses_the_cache(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    convert(seq, SYSTEM, vendor=VENDOR)
    with pytest.raises(ValueError, match="cannot load"):
        segmentation(seq, SYSTEM, cache_ext=".pseg")


def test_a_cache_an_earlier_revision_wrote_is_refused(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    cache = convert(seq, SYSTEM)
    header = bytearray(cache.read_bytes())
    revision = struct.unpack_from("<i", header, 12)[0]
    assert revision >= 8
    struct.pack_into("<i", header, 12, revision - 1)
    cache.write_bytes(bytes(header))
    with pytest.raises(ValueError, match="cannot load"):
        segmentation(seq, SYSTEM, cache_ext=".pseg")
    with pytest.raises(ValueError, match="cannot load"):
        ir.played_blocks(seq)


def test_an_edited_file_is_refused_when_verification_is_asked(tmp_path):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    # An edit the sequence survives, so what refuses it is the signature.
    seq.write_text(seq.read_text().replace("TE 0.005", "TE 0.006", 1))
    with pytest.raises(ValueError):
        convert(seq, SYSTEM)
    assert convert(seq, SYSTEM, verify_signature=False).is_file()


def _rf_sequence(flips):
    """A pulse and a gradient per repetition, with ``flips[i]`` in repetition i."""
    sequence = pp.Sequence(pp.Opts())
    gradient = pp.make_trapezoid("x", flat_area=1000, flat_time=1e-3)
    for flip in flips:
        sequence.add_block(
            pp.make_sinc_pulse(flip_angle=flip, duration=1e-3, use="excitation")
        )
        sequence.add_block(gradient)
    return sequence


def _rf_train(path, flips):
    """:func:`_rf_sequence` written to ``path``."""
    _rf_sequence(flips).write(path)
    return path


def test_a_subsequence_says_whether_its_rf_amplitude_varies_across_repetitions(
    tmp_path,
):
    varying = _rf_train(tmp_path / "varying.seq", [0.1, 0.2, 0.3, 0.4])
    constant = _rf_train(tmp_path / "constant.seq", [0.1] * 4)
    assert (
        segmentation(varying, SYSTEM)["subsequences"][0]["rf_amplitude_variable"] == 1
    )
    assert (
        segmentation(constant, SYSTEM)["subsequences"][0]["rf_amplitude_variable"] == 0
    )


def test_the_cache_carries_the_variable_rf_amplitude_flag(tmp_path):
    # What a reader does with the RF definitions depends on it: a variable
    # subsequence reports a positional-max envelope rather than one instance.
    seq = _rf_train(tmp_path / "varying.seq", [0.1, 0.2, 0.3, 0.4])
    convert(seq, SYSTEM)
    assert segmentation(seq, SYSTEM, cache_ext=".pseg") == segmentation(seq, SYSTEM)


def test_a_chain_of_many_files_whose_rf_amplitude_varies_converts(tmp_path):
    """Each such file leaves a note in the conversion's diagnostic; six outgrow it."""
    chain = [_rf_sequence([0.1, 0.2, 0.3, 0.4]) for _ in range(6)]
    first = Path(sequences.write(tmp_path / "sequence.seq", chain)[0])
    convert(first, SYSTEM)
    loaded = segmentation(first, SYSTEM, cache_ext=".pseg")["subsequences"]
    assert [unit["rf_amplitude_variable"] for unit in loaded] == [1] * len(chain)
    assert len(heaviest_repetitions(chain, SYSTEM)) == len(chain)


def _prescan_chain(path):
    """Write a prescan of one delay and a scan of three ADC repetitions as a chain; return its first file."""
    adc = pp.make_adc(num_samples=64, duration=3.2e-3, system=SYSTEM)
    prescan, scan = pp.Sequence(SYSTEM), pp.Sequence(SYSTEM)
    prescan.add_block(pp.make_delay(5e-3))
    for _ in range(3):
        scan.add_block(adc)
        scan.add_block(pp.make_delay(5e-3))
    return Path(sequences.write(path, [prescan, scan])[0])


def test_a_prescan_chain_converts_as_subsequences(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    convert(first, SYSTEM)
    assert segmentation(first, SYSTEM)["num_subsequences"] == 2


def test_a_chain_plays_its_prescan_file_then_its_scan(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    convert(first, SYSTEM)
    _played_as_designed(first)


def test_each_file_of_a_chain_carries_its_sar_ratios_into_the_cache(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    ratios = [SarRatio(0.25, 0.125), SarRatio(0.75, 0.5)]
    convert(first, SYSTEM, sar_ratios=ratios)
    loaded = segmentation(first, SYSTEM, cache_ext=".pseg")["subsequences"]
    assert [
        SarRatio(x["vop_sar_ratio"], x["vop_global_sar_ratio"]) for x in loaded
    ] == ratios


def test_each_file_of_a_chain_carries_its_sound_pressure_levels_into_the_cache(
    tmp_path,
):
    first = _prescan_chain(tmp_path / "sequence.seq")
    levels = [SplLevels(80.5, 60.25), SplLevels(112.0, 95.5)]
    convert(first, SYSTEM, spl_levels=levels)
    loaded = segmentation(first, SYSTEM, cache_ext=".pseg")["subsequences"]
    assert [SplLevels(x["spl_peak_db"], x["spl_average_dba"]) for x in loaded] == (
        levels
    )


def test_a_cache_written_without_sound_pressure_levels_reads_minus_one(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    convert(first, SYSTEM)
    loaded = segmentation(first, SYSTEM, cache_ext=".pseg")["subsequences"]
    assert {(x["spl_peak_db"], x["spl_average_dba"]) for x in loaded} == {(-1.0, -1.0)}


def test_a_file_without_gradients_carries_zero_db_not_the_absent_mark(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    silent = SplLevels(float("-inf"), float("-inf"))
    convert(first, SYSTEM, spl_levels=[silent, silent])
    loaded = segmentation(first, SYSTEM, cache_ext=".pseg")["subsequences"]
    assert {(x["spl_peak_db"], x["spl_average_dba"]) for x in loaded} == {(0.0, 0.0)}


def test_a_chain_takes_one_set_of_sound_pressure_levels_per_file(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    with pytest.raises(ValueError, match="one set of sound pressure levels per file"):
        convert(first, SYSTEM, spl_levels=[SplLevels(1.0, 1.0)])


def test_a_chain_takes_one_sar_ratio_per_file(tmp_path):
    first = _prescan_chain(tmp_path / "sequence.seq")
    with pytest.raises(ValueError, match="one SAR ratio per file"):
        convert(first, SYSTEM, sar_ratios=[SarRatio(1.0, 1.0)])


def _reader_lines(s):
    lines = [
        f"num_subsequences {s['num_subsequences']}",
        f"num_segments {s['num_segments']}",
        f"max_adc_samples {s['max_adc_samples']}",
        f"total_readouts {s['total_readouts']}",
    ]
    for i, x in enumerate(s["subsequences"]):
        lines.append(
            f"subsequence {i} num_trs {x['num_trs']} tr_size {x['tr_size']} "
            f"num_unique_adcs {x['num_unique_adcs']} num_unique_rf {x['num_unique_rf']} "
            f"vop_sar_ratio {x['vop_sar_ratio']:g} "
            f"vop_global_sar_ratio {x['vop_global_sar_ratio']:g} "
            f"spl_peak_db {x['spl_peak_db']:g} spl_average_dba {x['spl_average_dba']:g}"
        )
        t, w = x["tr_timing"], x["rf_window"]
        lines.append(
            f"timing {i} num_copies {t['num_copies']} played_us {t['played_us']:g} "
            f"shortest_copy_us {t['shortest_copy_us']:g} "
            f"longest_copy_us {t['longest_copy_us']:g} "
            f"hyper_copies {t['hyper_copies']} hyper_us {t['hyper_us']:g} "
            f"rf_window plays {w['plays']} start_us {w['start_us']:g} "
            f"span_us {w['span_us']:g}"
        )
        lines += [
            f"wave {i} {n} points {w['points']} peak "
            + " ".join(f"{v:.4f}" for v in w["peak"])
            for n, w in enumerate(x["waves"])
        ]
    lines += [
        f"segment {i} duration_us {x['duration_us']} num_blocks {x['num_blocks']} "
        f"start_block {x['start_block']} is_nav {x['is_nav']}"
        for i, x in enumerate(s["segments"])
    ]
    return lines


def _stretch_lines(seq, count):
    lines = []
    for i in range(count):
        for k, stretch in enumerate(("heaviest", "heaviest_repetition")):
            r = gradient_stretch(seq, i, stretch)
            lines.append(
                f"stretch {i} {k} rc 1 first {r['first_position']} "
                f"positions {r['num_positions']} points {r['time_us'].size} "
                f"duration_us {r['duration_us']:.1f}"
            )
    return lines


def test_every_public_initializer_fills_the_structure_it_is_for(
    tmp_path, scanner_build
):
    """An initializer nothing expands is one nothing checks.

    Each is a list of values in a header, and a structure that gains, loses or
    reorders a field leaves every one of them wrong in a way that compiles
    until a translation unit finally writes one down. This writes them all
    down, with warnings as errors.
    """
    scanner_build(
        tmp_path, "check_initializers.c", "check_initializers", "-Wall", "-Werror"
    )


def test_a_diagnostic_appended_past_its_capacity_is_cut_and_nothing_past_it_written(
    tmp_path, scanner_build
):
    program = scanner_build(
        tmp_path,
        "check_diagnostic_append.c",
        "check_diagnostic_append",
        "-Wall",
        "-Werror",
    )
    result = subprocess.run([str(program)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "ALL PASS" in result.stdout


@pytest.fixture(name="scanner_reader", scope="module")
def scanner_reader_fixture(tmp_path_factory, scanner_build):
    """The cache reader compiled as a scanner builds it."""
    return scanner_build(
        tmp_path_factory.mktemp("reader"), "read_cache_summary.c", "read_cache_summary"
    )


@pytest.mark.parametrize(
    "name",
    [
        "gre_2d_3sl.seq",
        "epi_2d_main.seq",
        "mprage_stack_of_spirals_3d.seq",
        "zte_3d.seq",
    ],
)
def test_a_vendor_cache_written_here_loads_in_the_scanner_reader(
    name, tmp_path, scanner_reader
):
    seq = _copy(name, tmp_path)
    cache = convert(
        seq, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    expected = segmentation(seq, SYSTEM, label_column_map=LABELS)
    # This build loads vendor-neutral caches alone.
    convert(seq, SYSTEM)
    assert printed.splitlines() == _reader_lines(expected) + _stretch_lines(
        seq, expected["num_subsequences"]
    )


def test_a_repetition_past_a_32_bit_count_of_microseconds_reads_the_same_in_the_scanner_reader(
    tmp_path, scanner_reader
):
    """A file that does not repeat is one repetition however long it plays.

    Three gradients of their own lengths, each followed by 15 minutes of wait,
    play 45 minutes, past the 2^31 microseconds a 32-bit scanner build's long
    holds.
    """
    sequence = pp.Sequence(SYSTEM)
    for index in range(3):
        sequence.add_block(
            pp.make_trapezoid("x", amplitude=1000, flat_time=1e-3 + index * 1e-4)
        )
        sequence.add_block(pp.make_delay(900.0))
    seq = tmp_path / "three_quarters_of_an_hour.seq"
    sequence.write(seq)
    cache = convert(
        seq, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    expected = segmentation(seq, SYSTEM, label_column_map=LABELS)
    (unit,) = expected["subsequences"]
    assert unit["tr_size"] == len(sequence)
    assert unit["tr_timing"]["played_us"] > 2.0**31
    convert(seq, SYSTEM)
    assert printed.splitlines() == _reader_lines(expected) + _stretch_lines(
        seq, expected["num_subsequences"]
    )


def test_a_block_carrying_only_a_digital_output_keeps_its_own_duration(
    tmp_path, scanner_reader
):
    """A block with nothing but a trigger out is not a pure delay.

    A pure delay plays as one block raster with each instance's own wait, but
    an output trigger is placed inside its block, so the block keeps the
    duration its file gives it.
    """
    sequence = pp.Sequence(SYSTEM)
    for _ in range(2):
        sequence.add_block(pp.make_trapezoid("x", amplitude=1000, flat_time=1e-3))
        sequence.add_block(
            pp.make_delay(2e-3),
            pp.make_digital_output_pulse("ext1", delay=20e-6, duration=100e-6),
        )
    seq = tmp_path / "trigger_out.seq"
    sequence.write(seq)
    cache = convert(
        seq, SYSTEM, vendor=VENDOR, label_column_map=LABELS, cache_ext=".cache"
    )
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    single = [
        int(m.group(1))
        for m in re.finditer(r"segment \d+ duration_us (\d+) num_blocks 1 ", printed)
    ]
    assert 2000 in single


@pytest.mark.parametrize(("channel", "code"), [("physio1", 1), ("physio2", 2)])
def test_the_scanner_reader_names_the_input_each_instance_waits_for(
    channel, code, tmp_path, scanner_build
):
    """A trigger delay and a plain delay share a definition, so only the instance can say.

    The first and the last repetition wait for a trigger on ``channel``, the
    middle one for nothing, and every instance reads as the scan plays it.
    """
    rf = pp.make_block_pulse(0.2, duration=5e-4, system=SYSTEM)
    gx = pp.make_trapezoid("x", flat_area=2e3, flat_time=2e-3, system=SYSTEM)
    adc = pp.make_adc(64, duration=2e-3, delay=gx.rise_time, system=SYSTEM)
    sequence = pp.Sequence(SYSTEM)
    for waits in (True, False, True):
        trigger = [pp.make_trigger(channel, duration=5e-4)] if waits else []
        sequence.add_block(pp.make_delay(1e-3), *trigger)
        sequence.add_block(rf)
        sequence.add_block(gx, adc)
        sequence.add_block(pp.make_delay(2e-3))
    seq = tmp_path / "gated.seq"
    sequence.write(str(seq))
    convert(seq, SYSTEM, vendor=VENDOR, label_column_map=LABELS)
    reader = scanner_build(
        tmp_path, "read_instance_triggers.c", "read_instance_triggers"
    )
    printed = subprocess.run(
        [str(reader), str(seq)], capture_output=True, text=True, check=True
    ).stdout.splitlines()

    # This build plays vendor-neutral caches alone.
    convert(seq, SYSTEM)
    blocks = ir.playout(seq, ir.WaveBudget(10**6, 10.0))["blocks"]
    first = blocks["position"] == 0
    played = [
        f"instance {s} {p} {c}"
        for s, p, c in zip(
            blocks["subsequence"][first],
            blocks["first_position"][first],
            blocks["trigger_channel"][first],
            strict=True,
        )
    ]
    assert printed[:-1] == played
    # The first blocks of the first and the last repetition, four blocks each.
    waiting = [line.split()[2] for line in printed[:-1] if line.endswith(f" {code}")]
    assert waiting == ["0", "8"]
    assert printed[-1] == "past_the_stream -1"


def _plan_lines(plan):
    lines = [
        f"wave_plan rc 1 mode {('none', 'resident', 'streamed').index(plan['mode'])} "
        f"samples {' '.join(str(n) for n in plan['samples'])}"
    ]

    def region(what, i, j, r):
        offsets = " ".join(str(o) for o in r["offset"])
        return (
            f"{what} {i} {j} offset {offsets} samples {r['samples']} "
            f"start_us {r['start_us']:.3f}"
        )

    for i, waves in enumerate(plan["waves"]):
        lines += [region("wave", i, j, r) for j, r in enumerate(waves)]
    for i, positions in enumerate(plan["slots"]):
        slots = [slot for ring in positions for slot in ring]
        lines += [region("slot", i, j, r) for j, r in enumerate(slots)]
    return lines


def _vendor_cache(seq, budget):
    return convert(
        seq,
        SYSTEM,
        vendor=VENDOR,
        label_column_map=LABELS,
        cache_ext=".cache",
        wave_budget=budget,
    )


def _swept(directory, mode):
    """Spokes whose waves memory holds at once, or must stream, and that memory."""
    seq = directory / "swept_spokes.seq"
    write_swept_spokes(seq, SYSTEM)
    convert(seq, SYSTEM)
    plan = ir.plan_waves(seq, ir.WaveBudget(10**6, 4.0))
    budget = 10**6 if mode == "resident" else max(plan["streamed_samples"])
    return seq, budget


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_the_scanner_reader_reads_the_layout_the_host_gave_the_waves(
    mode, tmp_path, scanner_reader
):
    seq, max_samples = _swept(tmp_path, mode)
    cache = _vendor_cache(seq, ir.WaveBudget(max_samples, 4.0))
    printed = subprocess.run(
        [
            str(scanner_reader),
            str(cache),
            str(seq.stat().st_size),
            str(max_samples),
            "4",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    first = printed.index(next(x for x in printed if x.startswith("wave_plan")))
    last = printed.index(next(x for x in printed if x.startswith("prepare")))
    # This build loads vendor-neutral caches alone.
    convert(seq, SYSTEM)
    plan = ir.plan_waves(seq, ir.WaveBudget(max_samples, 4.0))
    assert plan["mode"] == mode
    assert printed[first:last] == _plan_lines(plan)


def _playout_lines(record):
    """What the scanner reader prints of both stages, from the host's record."""
    blocks = record["blocks"]
    loads = record["loads"]
    streamed = record["mode"] == "streamed"
    lines = [
        f"prepare rc 1 positions {record['positions']['segment'].size} "
        f"loads {0 if streamed else loads}"
    ]
    for n in range(blocks["segment"].size):
        if blocks["position"][n] == 0:
            lines.append(
                f"instance {blocks['subsequence'][n]} {blocks['segment'][n]} "
                f"{blocks['instance'][n]} {blocks['slot'][n]} {blocks['first_position'][n]}"
            )
        if blocks["wave"][n] >= 0:
            offsets = " ".join(str(o) for o in blocks["wave_offset"][n])
            lines.append(
                f"block {n} wave {blocks['wave'][n]} offset {offsets} "
                f"samples {blocks['wave_samples'][n]}"
            )
    lines.append(
        f"scan rc 1 instances {record['instances']} blocks {blocks['segment'].size} "
        f"loads {loads if streamed else 0}"
    )
    return lines


@pytest.mark.parametrize("mode", ["resident", "streamed"])
def test_the_scanner_reader_plays_the_waves_as_the_host_records_them(
    mode, tmp_path, scanner_reader
):
    seq, max_samples = _swept(tmp_path, mode)
    cache = _vendor_cache(seq, ir.WaveBudget(max_samples, 4.0))
    printed = subprocess.run(
        [
            str(scanner_reader),
            str(cache),
            str(seq.stat().st_size),
            str(max_samples),
            "4",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    first = printed.index(next(x for x in printed if x.startswith("prepare")))
    # This build loads vendor-neutral caches alone.
    convert(seq, SYSTEM)
    record = ir.playout(seq, ir.WaveBudget(max_samples, 4.0))
    assert record["mode"] == mode
    assert printed[first:] == _playout_lines(record)


def test_the_scanner_reader_refuses_a_layout_made_for_another_budget(
    tmp_path, scanner_reader
):
    seq = _copy("zte_3d.seq", tmp_path)
    cache = _vendor_cache(seq, ir.WaveBudget(3000, 4.0))
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size), "3000", "2"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "wave_plan rc -252 mode 0 samples 0 0 0" in printed
    assert not any(line.startswith("prepare") for line in printed)


# A scanner build whose waveform memory holds signed 16-bit samples.
SHORT_SAMPLES = (
    "-DPULSEG_WAVE_SAMPLE=short",
    "-DPULSEG_WAVE_FULL_SCALE=32767",
    "-DPULSEG_WAVE_QUANTIZE(x)=((short)((x) < 0.0 ? (x) - 0.5 : (x) + 0.5))",
)


@pytest.fixture(name="sample_printers", scope="module")
def sample_printers_fixture(tmp_path_factory, scanner_build):
    """The sample printer built with the default float samples, and with SHORT_SAMPLES."""
    directory = tmp_path_factory.mktemp("samples")
    return (
        scanner_build(directory, "print_wave_samples.c", "float_samples"),
        scanner_build(
            directory, "print_wave_samples.c", "short_samples", *SHORT_SAMPLES
        ),
    )


def _printed(printer, *args):
    return [
        line.split()
        for line in subprocess.run(
            [str(printer), *(str(a) for a in args)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
    ]


def _short(scaled):
    """The SHORT_SAMPLES sample of a scaled value, clamped to full scale."""
    x = min(max(scaled, -32767.0), 32767.0)
    return int(x - 0.5) if x < 0.0 else int(x + 0.5)


def _single(value):
    return float(np.float32(value))


def test_a_scanner_build_scales_unit_peak_values_to_its_full_scale_and_clamps_them(
    sample_printers,
):
    values = [0.5, -0.25, 1.0, 1.5, -2.0, 0.1, -1e-6]
    floats, shorts = (_printed(p, "values", *values)[0] for p in sample_printers)
    assert shorts[1:] == [str(_short(_single(v) * 32767.0)) for v in values]
    assert shorts[1:6] == ["16384", "-8192", "32767", "32767", "-32767"]
    # The default build keeps the values, clamped to unit peak.
    assert [_single(f) for f in floats[1:]] == [
        min(max(_single(v), -1.0), 1.0) for v in values
    ]


def test_a_scanner_build_wraps_a_phase_into_one_turn_and_plays_pi_at_full_scale(
    sample_printers,
):
    def expected(rad):
        rad -= 2.0 * np.pi * np.floor((rad + np.pi) / (2.0 * np.pi))
        return str(_short(rad * (32767.0 / np.pi)))

    cycles = [0.1, 0.6, -0.3, 0.5, 1.1]
    radians = [1.0, -2.0, 4.0]
    _, shorts = sample_printers
    assert _printed(shorts, "cycles", *cycles)[0][1:] == [
        expected(_single(c) * 2.0 * np.pi) for c in cycles
    ]
    assert _printed(shorts, "radians", *radians)[0][1:] == [
        expected(_single(r)) for r in radians
    ]
    # Half a turn is the start of the turn a phase is wrapped into.
    assert _printed(shorts, "cycles", 0.5, -0.5)[0][1:] == ["-32767", "-32767"]


@pytest.mark.parametrize("max_samples", [10**6, 3000])
def test_a_scanner_build_loads_each_wave_as_its_float_samples_at_its_own_sample_type(
    max_samples, tmp_path, sample_printers
):
    seq = _copy("zte_3d.seq", tmp_path)
    cache = _vendor_cache(seq, ir.WaveBudget(max_samples, 4.0))
    args = ("loads", cache, seq.stat().st_size, max_samples, 4)
    floats, shorts = (_printed(p, *args) for p in sample_printers)
    assert len(floats) == len(shorts) > 0
    for f, s in zip(floats, shorts, strict=True):
        assert f[:6] == s[:6]
        assert s[6:] == [str(_short(_single(v) * 32767.0)) for v in f[6:]]
    if max_samples == 10**6:
        _assert_the_host_samples_the_waves_loaded(seq, floats, max_samples)


def _assert_the_host_samples_the_waves_loaded(seq, loads, max_samples):
    """Each resident load holds the samples the host gives its wave's region."""
    # This build loads vendor-neutral caches alone.
    convert(seq, SYSTEM)
    budget = ir.WaveBudget(max_samples, 4.0)
    plan = ir.plan_waves(seq, budget)
    for load in loads:
        subsequence, wave, axis = (int(v) for v in load[1:4])
        region = plan["waves"][subsequence][wave]
        assert int(load[4]) == region["offset"][axis]
        host = sample_wave(seq, (subsequence, wave), region, budget)[axis]
        np.testing.assert_allclose([float(v) for v in load[6:]], host, atol=1e-6)


def test_the_scanner_reader_reads_the_sar_ratios_a_cache_carries(
    tmp_path, scanner_reader
):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    cache = convert(
        seq,
        SYSTEM,
        vendor=VENDOR,
        label_column_map=LABELS,
        cache_ext=".cache",
        sar_ratios=[SarRatio(0.75, 0.5)],
    )
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (line,) = (x for x in printed.splitlines() if x.startswith("subsequence 0 "))
    assert line.endswith(
        "vop_sar_ratio 0.75 vop_global_sar_ratio 0.5 spl_peak_db -1 spl_average_dba -1"
    )


def test_the_scanner_reader_reads_the_sound_pressure_levels_a_cache_carries(
    tmp_path, scanner_reader
):
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    cache = convert(
        seq,
        SYSTEM,
        vendor=VENDOR,
        label_column_map=LABELS,
        cache_ext=".cache",
        spl_levels=[SplLevels(112.5, 96.25)],
    )
    printed = subprocess.run(
        [str(scanner_reader), str(cache), str(seq.stat().st_size)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (line,) = (x for x in printed.splitlines() if x.startswith("subsequence 0 "))
    assert line.endswith("spl_peak_db 112.5 spl_average_dba 96.25")


def _readouts(sequence):
    for index in range(1, len(sequence) + 1):
        block = sequence.get_block(index)
        if block.adc is not None:
            yield block


def test_a_prescribed_offset_moves_every_readout_of_a_file_by_one_frequency():
    """A file names one ADC row from many blocks; each readout is moved once."""
    sequence = pp.Sequence()
    sequence.read(FIXTURES / "gre_2d_3sl.seq")

    prescribe(sequence, (0.01, 0.0, 0.0))

    for block in _readouts(sequence):
        assert block.adc.freq_offset == pytest.approx(0.01 * block.gx.amplitude)


def test_a_prescribed_slice_offset_moves_every_excitation_by_one_frequency():
    designed, moved = pp.Sequence(), pp.Sequence()
    designed.read(FIXTURES / "gre_2d_3sl.seq")
    moved.read(FIXTURES / "gre_2d_3sl.seq")

    prescribe(moved, (0.0, 0.0, 0.004))

    for index in range(1, len(moved) + 1):
        pulse = moved.get_block(index).rf
        if pulse is not None:
            added = pulse.freq_offset - designed.get_block(index).rf.freq_offset
            assert added == pytest.approx(0.004 * moved.get_block(index).gz.amplitude)


def test_a_zero_offset_writes_the_cache_as_designed_and_another_does_not(tmp_path):
    source = _copy("gre_2d_3sl.seq", tmp_path)
    caches = []
    for offset in (None, (0.0, 0.0, 0.0), (0.0, 0.02, 0.0)):
        caches.append(ir.convert(source, SYSTEM, fov_offset=offset).read_bytes())
    assert caches[0] == caches[1] != caches[2]


def test_an_offset_is_three_values():
    with pytest.raises(ValueError, match="three values"):
        prescribe(pp.Sequence(), (0.01, 0.0))


def _lobe_waveform():
    """A sine lobe on the gradient raster, in Hz/m.

    Its samples sit half a raster inside the event, so the last one is live
    whatever value a library row stores for the lobe's end.
    """
    count = 50
    return 0.5 * SYSTEM.max_grad * np.sin(np.pi * (np.arange(count) + 0.5) / count)


def _lobe(path, last):
    """A pulse, then the lobe on x, starting at zero and ending at ``last`` Hz/m."""
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(
        pp.make_sinc_pulse(
            flip_angle=0.1, duration=1e-3, use="excitation", system=SYSTEM
        )
    )
    sequence.add_block(
        pp.make_arbitrary_grad(
            "x", _lobe_waveform(), first=0.0, last=last, system=SYSTEM
        )
    )
    sequence.write(path)
    return path


def test_a_gradient_its_file_ends_at_zero_may_end_the_repetition(tmp_path):
    assert _lobe_waveform()[-1] > 100.0
    assert ir.convert(_lobe(tmp_path / "lobe.seq", last=0.0), SYSTEM).is_file()


def test_a_gradient_its_file_ends_live_may_not_end_the_repetition(tmp_path):
    seq = _lobe(tmp_path / "live.seq", last=float(_lobe_waveform()[-1]))
    with pytest.raises(ValueError, match="does not end with zero gradient"):
        ir.convert(seq, SYSTEM)


def test_a_file_within_the_scanner_limits_has_no_problem():
    """The fixture's 20 us gradient raster times its waveforms, not the scanner's 10 us."""
    assert ir.check_limits(FIXTURES / "gre_2d_3sl.seq", SYSTEM) == []


def test_a_gradient_beyond_the_scanner_limits_is_a_problem():
    weak = pp.Opts(max_grad=5.0, grad_unit="mT/m", max_slew=20.0, slew_unit="T/m/s")
    assert ir.check_limits(FIXTURES / "gre_2d_3sl.seq", weak) == [
        "gradient amplitude of 39.7 mT/m on z in block 2 exceeds 5.0 mT/m",
        "slew rate of 165.3 T/m/s on z in block 2 exceeds 20.0 T/m/s",
    ]


def test_a_dead_time_the_file_does_not_leave_is_a_timing_problem():
    slow = copy.copy(SYSTEM)
    slow.adc_dead_time = 1e-3
    (problem,) = ir.check_limits(FIXTURES / "gre_2d_3sl.seq", slow)
    assert problem.startswith("timing: ")
    assert "more)" in problem


@pytest.mark.parametrize(("raster", "converts"), [(20e-6, True), (15e-6, False)])
def test_a_file_raster_converts_only_as_an_integer_multiple_of_the_scanners(
    tmp_path, raster, converts
):
    on_file = pp.Opts(grad_raster_time=raster, block_duration_raster=raster)
    seq = pp.Sequence(on_file)
    seq.add_block(pp.make_trapezoid("x", area=100, system=on_file))
    seq.write(tmp_path / "raster.seq")
    if converts:
        convert(tmp_path / "raster.seq", SYSTEM)
    else:
        with pytest.raises(ValueError, match="neither a whole multiple nor a whole"):
            convert(tmp_path / "raster.seq", SYSTEM)


def test_each_problem_of_a_chain_names_its_file():
    weak = pp.Opts(max_grad=5.0, grad_unit="mT/m", max_slew=170.0, slew_unit="T/m/s")
    problems = ir.check_limits(FIXTURES / "dedup_gre_pair.seq", weak)
    assert [problem.split(":")[0] for problem in problems] == [
        "dedup_gre_pair.seq",
        "dedup_gre_pair_b.seq",
    ]


@pytest.fixture(name="replay_driver", scope="module")
def replay_driver_fixture(tmp_path_factory, scanner_build):
    """A scan loop whose backend can ask for an instance again."""
    return scanner_build(
        tmp_path_factory.mktemp("replay"), "replay_an_instance.c", "replay_an_instance"
    )


def _played(driver, seq_path, replay_at):
    done = subprocess.run(
        [str(driver), str(seq_path), str(replay_at)],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.split() for line in done.stdout.splitlines()]


def test_an_instance_the_backend_asks_for_again_is_played_again(
    replay_driver, tmp_path
):
    """A scan may judge a measurement only once it has made it.

    A tracker that rejects the repetition a subject moved during wants that
    repetition again, under the corrected pose. The decision is already made
    by the time the instance has played, so the backend says so there, and the
    loop returns to the instance's first block.
    """
    seq = _copy("gre_2d_3sl.seq", tmp_path)
    # The driver loads the cache beside the sequence, as a scanner does, so it
    # is written under the extension that build derives.
    convert(seq, SYSTEM, vendor=VENDOR, label_column_map=LABELS)

    once = _played(replay_driver, seq, -1)
    again = _played(replay_driver, seq, 1)

    plain = [row[1:] for row in once if row[0] == "played"]
    replayed = [row[1:] for row in again if row[0] == "played"]
    asked = [row[1:] for row in again if row[0] == "replay"]
    assert len(asked) == 1, "the backend asked for no replay"
    instance = asked[0]

    # The instance asked for again is played twice under the same number: it
    # has not been played, so nothing counts it.
    assert replayed.count(instance) == 2

    # Every instance is otherwise the one it was, in the order it was, so the
    # replay did not renumber the scan behind it.
    without, seen = [], False
    for row in replayed:
        if row == instance and not seen:
            seen = True
            continue
        without.append(row)
    assert without == plain

    # And it is played from its first block, not from its second.
    blocks = [row[1:] for row in again if row[0] == "block"]
    its = [row[2] for row in blocks if row[:2] == instance]
    assert its == its[: len(its) // 2] * 2
    assert its[0] == "0"


def test_an_offset_chain_counts_the_gradient_area_on_across_its_files(tmp_path):
    def unit():
        sequence = pp.Sequence(SYSTEM)
        sequence.add_block(pp.make_block_pulse(0.5, duration=1e-3, system=SYSTEM))
        sequence.add_block(
            pp.make_trapezoid("y", area=1030, duration=2e-3, system=SYSTEM)
        )
        sequence.add_block(pp.make_adc(10, duration=1e-3, system=SYSTEM))
        return sequence

    whole = unit()
    for index in range(1, len(whole) + 1):
        whole.add_block(whole.get_block(index))
    offset = (0.0, 0.01, 0.0)
    first = sequences.write(tmp_path / "chain.seq", [unit(), unit()])[0]
    ir.convert(first, SYSTEM, fov_offset=offset)
    single = tmp_path / "whole.seq"
    whole.write(str(single))
    ir.convert(single, SYSTEM, fov_offset=offset)

    played = [ir.playout(path, pulses=False)["blocks"] for path in (first, single)]
    for name in ("rf_phase_rad", "adc_phase_rad"):
        np.testing.assert_allclose(
            np.mod(played[0][name], 2.0 * np.pi),
            np.mod(played[1][name], 2.0 * np.pi),
            atol=1e-5,
        )


def test_play_returns_the_output_trigger_each_block_fires(tmp_path):
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(pp.make_trapezoid("x", amplitude=1000, flat_time=1e-3))
    sequence.add_block(
        pp.make_delay(2e-3),
        pp.make_digital_output_pulse("ext1", delay=20e-6, duration=100e-6),
    )
    seq = tmp_path / "trigger.seq"
    sequence.write(seq)
    convert(seq, SYSTEM)
    played = ir.played_blocks(seq)
    assert played["trigger_channel"].tolist() == [-1, 3]
    assert played["trigger_delay_us"].tolist() == [0, 20]
    assert played["trigger_duration_us"].tolist() == [0, 100]


def test_play_returns_the_rf_shim_weights_of_each_rf_block(tmp_path):
    weights = np.array([1.0, 0.5 * np.exp(1j * np.pi / 3)])
    sequence = pp.Sequence(SYSTEM)
    pulse = pp.make_block_pulse(np.pi / 2, duration=1e-3, system=SYSTEM)
    sequence.add_block(pulse, pp.make_rf_shim(weights))
    sequence.add_block(pp.make_delay(1e-3))
    seq = tmp_path / "shim.seq"
    sequence.write(seq)
    convert(seq, SYSTEM)
    played = ir.played_blocks(seq)
    first, stop = played["rf_shim_span"][0]
    np.testing.assert_allclose(played["rf_shim"][first:stop], weights, atol=1e-5)
    assert played["rf_shim_span"][1, 0] == played["rf_shim_span"][1, 1]


def test_a_half_raster_gradient_plays_its_raster_centre_samples(tmp_path):
    """The scanner plays a gradient on its raster: every other sample."""
    raster = SYSTEM.grad_raster_time
    times = np.arange(1, 20) * raster / 2
    samples = 1e5 * np.sin(np.pi * times / (10 * raster))
    sequence = pp.Sequence(SYSTEM)
    sequence.add_block(
        pp.make_arbitrary_grad(
            "x", samples, oversampling=True, first=0, last=0, system=SYSTEM
        )
    )
    seq = tmp_path / "half.seq"
    sequence.write(str(seq))
    convert(seq, SYSTEM)

    at, values = _played_gradient(ir.played_blocks(seq, waveforms=True), 0, 0)

    centres = times[0::2]
    np.testing.assert_allclose(at[1:-1], centres, atol=1e-9)
    np.testing.assert_allclose(values[1:-1], samples[0::2], rtol=1e-5)


@pytest.mark.parametrize("varying", [False, True])
@pytest.mark.parametrize("family", ["busse", "pd"])
def test_padded_prescribed_trains_keep_one_active_segment_and_one_closing_delay(
    tmp_path, varying, family
):
    system = pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        rf_dead_time=100e-6,
        rf_ringdown_time=20e-6,
    )
    protocol = {
        "n_x": 32,
        "n_y": 32,
        "n_z": 16,
        "etl": 20,
        "te": None,
        "tr": 1.8,
        "n_dummy": 0,
        "flip_modulation": family,
    }
    if varying:
        protocol.update(
            etl_periphery=28,
            tr_periphery=0.9,
            busse_minimum_angle_periphery_deg=30,
            busse_centre_angle_periphery_deg=65,
        )
        if family == "pd":
            protocol["pd_final_angle_periphery_deg"] = 140
    sequence = sequences.fse3D_sequence(system, **protocol)
    path = tmp_path / "padded_fse.seq"
    sequence.write(path)
    assert segmentation(path, system)["num_segments"] == 2
