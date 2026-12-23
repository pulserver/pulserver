"""Independent reference for IR geometry, RF waveforms and MRD enrichment."""

import shutil
from pathlib import Path

import numpy as np
import pypulseqpp as pp
import pytest
from _playout_reference import trajectory
from _prescriptions import OFFSET, ORIENTATIONS, REFLECTED
from _zoo import SMALL, designed
from pypulseqpp import sequences
from pypulseqpp.sequences.sequence.se2D_sequence import se2d

from pulserver import ir
from pulserver.ir._convert import prescribe
from pulserver.mrd._sequence import read_chain
from pulserver.proxy import SequenceTable

ROOT = Path(__file__).parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "sequences"
SEQUENCES = [
    "dedup_gre_pair.seq",
    "epi_2d_main.seq",
    "gre_2d_3sl.seq",
    "mprage_stack_of_spirals_3d.seq",
    "zte_3d.seq",
]
SYSTEM = pp.Opts(
    max_grad=40.0,
    grad_unit="mT/m",
    max_slew=170.0,
    slew_unit="T/m/s",
    B0=3.0,
    rf_raster_time=1e-6,
    grad_raster_time=2e-5,
    adc_raster_time=1e-7,
    block_duration_raster=2e-5,
)
# A small fraction of the k-space spacing of every fixture.
K_TOLERANCE = 1e-3
MATRIX = 32


def _written(path, sequence):
    sequence.write(str(path))
    ir.convert(path, SYSTEM)
    return sequence


def _copy(name, directory):
    shutil.copytree(FIXTURES, directory, dirs_exist_ok=True)
    return directory / name


def _designed_trajectory(seq, rotation=None):
    """The k-space location of every ADC sample of a chain as its files design it, turned by ``rotation`` as the checks turn it."""
    files = [sequence for _, sequence in read_chain(seq)]
    if rotation is not None:
        files = [pp.TransformFOV(rotation=rotation).apply_to_sequence(s) for s in files]
    return np.concatenate(
        [sequence.calculate_kspace()[0] for sequence in files], axis=1
    )


def _fat_saturated_epi(path, system):
    """The main sequence of a 2D EPI that saturates fat before every shot, written to ``path`` and converted at ``system.B0``."""
    main = sequences.epi2D_sequence(n_x=32, n_y=16, n_dummy=0, fat_saturation=True)[-1]
    pp.io.write(main, path)
    ir.convert(path, system)
    design = pp.Sequence()
    design.read(str(path))
    return design


@pytest.mark.parametrize("rotation", ORIENTATIONS.values(), ids=ORIENTATIONS.keys())
@pytest.mark.parametrize("name", SEQUENCES)
def test_the_played_trajectory_is_the_one_each_file_designs_turned_as_it_is_checked(
    name, rotation, tmp_path
):
    seq = _copy(name, tmp_path)
    ir.convert(seq, SYSTEM)
    played = np.concatenate(trajectory(seq, rotation=rotation), axis=1)
    np.testing.assert_allclose(
        played, _designed_trajectory(seq, rotation), atol=K_TOLERANCE
    )


def test_the_prescription_turns_a_block_after_its_own_rotation_unless_it_is_labelled_norot(
    tmp_path,
):
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    rf = pp.make_block_pulse(np.pi / 2, duration=2e-4, system=SYSTEM)
    prephaser = pp.make_trapezoid("x", area=-500.0, duration=1e-3, system=SYSTEM)
    readout = pp.make_trapezoid("x", flat_area=1000.0, flat_time=2e-3, system=SYSTEM)
    adc = pp.make_adc(
        num_samples=64,
        duration=readout.flat_time,
        delay=readout.rise_time,
        system=SYSTEM,
    )
    seq = pp.Sequence(SYSTEM)
    # The prephaser plays unturned before a turned readout, then turned before
    # an unturned one; the readout carries a rotation of its own throughout.
    for norot in (1, 0):
        seq.add_block(rf, pp.make_label(label="NOROT", type="SET", value=0))
        seq.add_block(prephaser, pp.make_label(label="NOROT", type="SET", value=norot))
        seq.add_block(
            readout,
            adc,
            pp.make_rotation(quarter_turn),
            pp.make_label(label="NOROT", type="SET", value=1 - norot),
        )
    path = tmp_path / "scan.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    played = np.concatenate(trajectory(path, rotation=REFLECTED), axis=1)
    np.testing.assert_allclose(
        played, _designed_trajectory(path, REFLECTED), atol=K_TOLERANCE
    )
    logical = _designed_trajectory(path)
    assert not np.allclose(played, REFLECTED @ logical, atol=1.0)


@pytest.mark.parametrize("name", SEQUENCES)
def test_the_enrichment_states_the_trajectory_the_scanner_plays(name, tmp_path):
    seq = _copy(name, tmp_path)
    ir.convert(seq, SYSTEM)
    table = SequenceTable.read(seq)
    played = trajectory(seq)
    assert len(table) == len(played)
    for index, k in enumerate(played):
        np.testing.assert_allclose(table.readout_k(index), k, atol=K_TOLERANCE)


def test_every_spiral_interleave_plays_its_own_gradient_shape(tmp_path):
    seq = _copy("mprage_stack_of_spirals_3d.seq", tmp_path)
    ir.convert(seq, SYSTEM)
    played = ir.played_blocks(seq, waveforms=True)
    design = next(iter(read_chain(seq)))[1]
    shapes = set()
    for block in np.flatnonzero(played["adc"]):
        designed = design.get_block(int(block) + 1).gx
        start, stop = played["gradient_span"][block, 0]
        # The raster waveform's end values are held over its outer half intervals.
        waveform = played["gradient_waveform_hz_per_m"][start + 1 : stop - 1]
        np.testing.assert_allclose(waveform, designed.waveform, rtol=1e-5, atol=1.0)
        shapes.add(tuple(np.round(designed.waveform[:4])))
    assert len(shapes) > 1


def test_the_scanner_plays_an_rf_pulse_at_the_centre_its_design_records(tmp_path):
    """A centre away from the magnitude peak is the one the cache carries."""
    rf = pp.make_slr_pulse(np.pi / 2, duration=2e-3, center_pos=0.3, system=SYSTEM)
    seq = pp.Sequence(SYSTEM)
    seq.add_block(rf)
    seq.add_block(pp.make_delay(1e-3))
    path = tmp_path / "scan.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    played = ir.played_blocks(path, waveforms=True)
    peak = float(np.asarray(rf.t)[np.argmax(np.abs(np.asarray(rf.signal)))])
    assert abs(peak - rf.center) > 1e-4
    assert played["rf_center_us"][0] == pytest.approx(
        1e6 * (rf.delay + rf.center), abs=1e-3
    )


@pytest.mark.parametrize(
    "build",
    [
        lambda path: _fat_saturated_epi(path, pp.Opts(B0=3.0)),
        lambda path: _written(path, se2d(SYSTEM, n_x=MATRIX, n_y=MATRIX)),
    ],
    ids=["fat-saturated-epi", "spin-echo"],
)
def test_the_cache_plays_every_rf_pulse_as_its_design_draws_it(build, tmp_path):
    path = tmp_path / "scan.seq"
    design = build(path)
    played = ir.played_blocks(path, waveforms=True)
    pulses = np.flatnonzero(played["rf_amp_hz"])
    assert pulses.size
    for block in pulses:
        rf = design.get_block(int(block) + 1).rf
        start, stop = played["rf_span"][block]
        signal = np.asarray(rf.signal)
        np.testing.assert_allclose(
            played["rf_waveform_hz"][start:stop],
            signal,
            atol=1e-6 * np.abs(signal).max(),
        )
        np.testing.assert_allclose(
            played["rf_time_us"][start:stop], 1e6 * (rf.delay + rf.t), atol=1e-3
        )


def test_the_proxy_curvature_is_the_modulation_the_shift_stores(tmp_path):
    seq = _copy("epi_2d_main.seq", tmp_path)
    table = SequenceTable.read(seq, fov_offset_m=OFFSET)
    designed = []
    for _, sequence in read_chain(seq):
        prescribe(sequence, OFFSET)
        designed += [
            np.asarray(block.adc.phase_modulation, dtype=float).ravel()
            for block in (sequence.get_block(i) for i in range(1, len(sequence) + 1))
            if block.adc is not None
        ]
    assert len(designed) == len(table)
    assert any(modulation.size for modulation in designed)
    for index, stored in enumerate(designed):
        computed = table.readout_phase_modulation(index)
        if not stored.size:
            assert computed is None
            continue
        turned = np.angle(np.exp(1j * (computed - stored)))
        np.testing.assert_allclose(turned, 0.0, atol=1e-3)


def test_the_cache_carries_no_phase_modulation(tmp_path):
    seq = _copy("epi_2d_main.seq", tmp_path)
    ir.convert(seq, SYSTEM, fov_offset=OFFSET)
    assert ir.played_blocks(seq, waveforms=True)["adc_phase_modulation_rad"].size == 0


def test_a_phase_modulation_without_one_phase_per_sample_is_refused(tmp_path):
    seq = _copy("zte_3d.seq", tmp_path)
    text = seq.read_text()
    head, adc = text.split("[ADC]\n", 1)
    rows, rest = adc.split("\n\n", 1)
    rows = [
        row if row.startswith("#") else " ".join([*row.split()[:8], "51"])
        for row in rows.splitlines()
    ]
    seq.write_text(head + "[ADC]\n" + "\n".join(rows) + "\n\n" + rest)
    with pytest.raises(ValueError, match="phase modulation has 90"):
        ir.convert(seq, SYSTEM, verify_signature=False)


@pytest.fixture(scope="module", params=sorted(SMALL))
def design(request, tmp_path_factory):
    """The design as its file holds it, which keeps six significant digits of an amplitude."""
    name = request.param
    path = tmp_path_factory.mktemp(name) / "scan.seq"
    pp.io.write(designed(name), path)
    sequence = pp.Sequence()
    sequence.read(str(path))
    return name, sequence, path


@pytest.mark.parametrize("rotation", ORIENTATIONS.values(), ids=ORIENTATIONS.keys())
def test_every_shipped_sequence_plays_its_design_turned_as_it_is_checked(
    design, rotation
):
    _, sequence, path = design
    ir.convert(path, pp.Opts())
    played = np.concatenate(trajectory(path, rotation=rotation), axis=1)
    turned = pp.TransformFOV(rotation=rotation).apply_to_sequence(sequence)
    np.testing.assert_allclose(played, turned.calculate_kspace()[0], atol=K_TOLERANCE)
