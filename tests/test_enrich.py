from pathlib import Path

import ismrmrd
import ismrmrd.xsd
import numpy as np
import pypulseqpp as pp
import pytest
from _synthetic import DELTA_K, SAMPLES, add_readout
from pypulseqpp import sequences

from pulserver.mrd import AcquisitionFlag, EncodingSpace, diffusion_table
from pulserver.proxy._enrich import (
    SequenceTable,
    enrich_acquisition,
    enrich_header,
    header_fov_offset_m,
)

FIXTURES = Path(__file__).parent / "fixtures" / "sequences"

HEADER = """<?xml version="1.0"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
  <experimentalConditions><H1resonanceFrequency_Hz>63500000</H1resonanceFrequency_Hz></experimentalConditions>
  <encoding>
    <encodedSpace><matrixSize><x>1</x><y>1</y><z>1</z></matrixSize><fieldOfView_mm><x>1</x><y>1</y><z>1</z></fieldOfView_mm></encodedSpace>
    <reconSpace><matrixSize><x>1</x><y>1</y><z>1</z></matrixSize><fieldOfView_mm><x>1</x><y>1</y><z>1</z></fieldOfView_mm></reconSpace>
    <encodingLimits/>
    <trajectory>cartesian</trajectory>
  </encoding>
</ismrmrdHeader>
"""


def header():
    return ismrmrd.xsd.CreateFromDocument(HEADER)


def written(seq, tmp_path):
    path = tmp_path / "synthetic.seq"
    seq.write(path)
    return SequenceTable.read(path)


def fixture(name):
    return SequenceTable.read(FIXTURES / name)


def reference(name):
    return pp.io.read(FIXTURES / name)


def acquisitions(table, data=None):
    return [
        ismrmrd.Acquisition.from_array(
            np.ones((2, int(table.num_samples[index])), np.complex64)
            if data is None
            else data(index)
        )
        for index in range(len(table))
    ]


def readout_k(k, table, index):
    start = int(table.num_samples[:index].sum())
    return k[:, start : start + int(table.num_samples[index])]


def has(table, flag):
    return (table.flags & np.uint64(flag.value)) != 0


def add_partial_readout(seq, fraction, *labels):
    """A readout along x whose k starts at ``-fraction`` of its extent, so that its echo is not at its middle."""
    system = pp.Opts()
    gx = pp.make_trapezoid(
        "x", flat_area=SAMPLES * DELTA_K, flat_time=3.2e-3, system=system
    )
    adc = pp.make_adc(
        num_samples=SAMPLES, duration=3.2e-3, delay=gx.rise_time, system=system
    )
    seq.add_block(
        pp.make_trapezoid("x", area=-fraction * gx.area, duration=1e-3, system=system)
    )
    seq.add_block(gx, adc, *labels)


def enriched_encoding(table):
    """The first encoding of an empty header enriched from ``table``."""
    enriched = header()
    enrich_header(enriched, table)
    return enriched.encoding[0]


def designed(tmp_path, result):
    path = tmp_path / "designed.seq"
    sequences.write(path, result)
    return SequenceTable.read(path)


@pytest.mark.parametrize(
    "name", ["gre_2d_3sl.seq", "epi_2d_main.seq", "mprage_stack_of_spirals_3d.seq"]
)
def test_counters_are_the_labels_each_readout_sees(name):
    table = fixture(name)
    labels = reference(name).evaluate_labels(evolution="adc")
    for label in ("LIN", "PAR", "SLC", "SEG", "REP"):
        expected = np.broadcast_to(labels.get(label, 0), (len(table),))
        np.testing.assert_array_equal(table.counters.get(label, 0), expected)


def test_a_slice_closes_once_per_echo(tmp_path):
    seq = pp.Sequence(pp.Opts())
    for slc in range(2):
        for lin in range(3):
            for eco in range(2):
                add_readout(
                    seq,
                    pp.make_label("SLC", "SET", slc),
                    pp.make_label("LIN", "SET", lin),
                    pp.make_label("ECO", "SET", eco),
                )
    table = written(seq, tmp_path)
    closes = has(table, AcquisitionFlag.LAST_IN_SLICE)
    slc, eco, lin = (table.counters[name] for name in ("SLC", "ECO", "LIN"))
    assert closes.sum() == 4
    assert set(zip(slc[closes], eco[closes], strict=True)) == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    assert (lin[closes] == 2).all()


def test_only_the_last_readout_of_a_chain_ends_the_measurement():
    table = fixture("dedup_gre_pair.seq")
    ends = np.flatnonzero(has(table, AcquisitionFlag.LAST_IN_MEASUREMENT))
    assert ends.tolist() == [len(table) - 1]
    assert [space.subsequence for space in table.spaces] == [0, 1]


def test_a_chain_readout_carries_the_k_of_its_own_file():
    table = fixture("dedup_gre_pair.seq")
    files = [reference(name) for name in ("dedup_gre_pair.seq", "dedup_gre_pair_b.seq")]
    first_of_second = int(np.flatnonzero(table.encoding_space == 1)[0])
    for index in range(len(table)):
        file = int(index >= first_of_second)
        local = index - file * first_of_second
        k = files[file].calculate_kspace()[0]
        start = int(table.num_samples[file * first_of_second : index].sum())
        np.testing.assert_allclose(
            table.readout_k(index),
            k[:, start : start + int(table.num_samples[index])],
            atol=1e-6 * np.abs(k).max(),
            err_msg=f"row {index}, readout {local} of file {file}",
        )


def test_a_table_whose_readouts_all_have_a_path_holds_no_sequence():
    table = fixture("dedup_gre_pair.seq")
    assert all(file._runs.sequence is None for file in table._files)


def test_navigator_readouts_form_their_own_encoding_space(tmp_path):
    seq = pp.Sequence(pp.Opts())
    seq.set_definition("Matrix", [32, 3, 1])
    seq.set_definition("NavMatrix", [32, 1, 1])
    for lin in range(3):
        add_readout(
            seq, pp.make_label("LIN", "SET", lin), pp.make_label("NAV", "SET", 0)
        )
        add_readout(seq, pp.make_label("NAV", "SET", 1))
    table = written(seq, tmp_path)
    assert table.encoding_space.tolist() == [0, 1] * 3
    assert has(table, AcquisitionFlag.IS_NAVIGATION_DATA).tolist() == [False, True] * 3
    enriched = header()
    enrich_header(enriched, table)
    assert [encoding.encodedSpace.matrixSize.y for encoding in enriched.encoding] == [
        3,
        1,
    ]


def test_a_cartesian_readout_sampled_on_its_flat_top_carries_no_trajectory():
    table = fixture("gre_2d_3sl.seq")
    assert not table.spaces[0].ramp_sampled
    for index, acquisition in enumerate(acquisitions(table)):
        enrich_acquisition(acquisition, table, index)
        assert acquisition.trajectory_dimensions == 0
        assert acquisition.center_sample == table.center_sample[index]
    enriched = header()
    enrich_header(enriched, table)
    assert enriched.encoding[0].trajectory == ismrmrd.xsd.trajectoryType.CARTESIAN


def test_a_ramp_sampled_cartesian_readout_carries_its_k_as_one_axis():
    name = "epi_2d_main.seq"
    table = fixture(name)
    k_adc = reference(name).calculate_kspace()[0]
    assert table.spaces[0].ramp_sampled
    for index, acquisition in enumerate(acquisitions(table)):
        enrich_acquisition(acquisition, table, index)
        assert acquisition.trajectory_dimensions == 1
        np.testing.assert_allclose(
            acquisition.traj[:, 0],
            readout_k(k_adc, table, index)[0],
            rtol=1e-5,
            atol=1e-3,
        )
        assert acquisition.center_sample == table.center_sample[index]
    enriched = header()
    enrich_header(enriched, table)
    assert enriched.encoding[0].trajectory == ismrmrd.xsd.trajectoryType.CARTESIAN


@pytest.mark.parametrize("polarity", [1.0, -1.0])
def test_a_triangular_readout_carries_its_nonuniform_sampling_trajectory(
    tmp_path, polarity
):
    system = pp.Opts()
    seq = pp.Sequence(system)
    gradient = pp.make_trapezoid(
        "x", amplitude=polarity * 1e6, rise_time=160e-6, flat_time=0.0, system=system
    )
    seq.add_block(pp.make_trapezoid("x", area=-gradient.area / 2, system=system))
    seq.add_block(gradient, pp.make_adc(num_samples=32, duration=320e-6, system=system))
    seq.set_definition("Matrix", [32, 1, 1])
    seq.set_definition("FOV", [0.2, 0.2, 0.005])
    table = written(seq, tmp_path)
    (acquisition,) = acquisitions(table)

    enrich_acquisition(acquisition, table, 0)

    assert table.spaces[0].ramp_sampled
    assert acquisition.trajectory_dimensions == 1
    expected = np.asarray(seq.calculate_kspace()[0])[0]
    np.testing.assert_allclose(acquisition.traj[:, 0], expected, atol=1e-3)


@pytest.mark.parametrize("name", ["zte_3d.seq", "mprage_stack_of_spirals_3d.seq"])
def test_a_non_cartesian_readout_carries_its_absolute_k(name):
    table = fixture(name)
    k_adc = reference(name).calculate_kspace()[0]
    assert all(space.trajectory for space in table.spaces)
    for index, acquisition in enumerate(acquisitions(table)):
        enrich_acquisition(acquisition, table, index)
        k = readout_k(k_adc, table, index)
        dimensions = acquisition.trajectory_dimensions
        assert dimensions >= 2
        np.testing.assert_allclose(
            acquisition.traj, k[:dimensions].T, rtol=1e-5, atol=1e-3
        )
    enriched = header()
    enrich_header(enriched, table)
    assert enriched.encoding[0].trajectory == ismrmrd.xsd.trajectoryType.OTHER


def test_a_readout_carries_every_axis_its_encoding_space_varies_along(tmp_path):
    seq = pp.Sequence(pp.Opts())
    seq.add_block(pp.make_trapezoid("y", area=3 * DELTA_K, duration=1e-3))
    add_readout(seq)
    add_readout(seq, rotation=pp.make_rotation(np.pi / 2))
    path = tmp_path / "blade.seq"
    seq.write(path)
    table = SequenceTable.read(path)
    reference = pp.Sequence()
    reference.read(path)
    k_adc = reference.calculate_kspace()[0]
    assert table.trajectory_dimensions.tolist() == [2, 2]
    first = acquisitions(table)[0]
    enrich_acquisition(first, table, 0)
    np.testing.assert_allclose(first.traj[:, 1], 3 * DELTA_K, rtol=1e-5)
    np.testing.assert_allclose(
        first.traj, readout_k(k_adc, table, 0)[:2].T, rtol=1e-5, atol=1e-3
    )


def test_a_rotated_flat_readout_makes_its_space_non_cartesian(tmp_path):
    seq = pp.Sequence(pp.Opts())
    for angle in (0.0, np.pi / 2):
        add_readout(seq, rotation=pp.make_rotation(angle))
    assert written(seq, tmp_path).spaces[0].trajectory


def test_a_readout_whose_k_does_not_move_keeps_the_received_centre_sample(tmp_path):
    seq = pp.Sequence(pp.Opts())
    add_readout(seq, moving=False)
    table = written(seq, tmp_path)
    acquisition = acquisitions(table)[0]
    acquisition.center_sample = 7
    enrich_acquisition(acquisition, table, 0)
    assert acquisition.center_sample == 7
    assert acquisition.trajectory_dimensions == 0


def test_the_header_describes_each_encoding_space():
    table = fixture("gre_2d_3sl.seq")
    enriched = header()
    enrich_header(enriched, table)
    encoding = enriched.encoding[0]
    size = encoding.encodedSpace.matrixSize
    assert (size.x, size.y, size.z) == (64, 8, 1)
    fov = encoding.reconSpace.fieldOfView_mm
    assert (fov.x, fov.y, fov.z) == pytest.approx((220.0, 220.0, 4.83375))
    assert encoding.encodingLimits.slice.maximum == 2
    assert encoding.encodingLimits.kspace_encoding_step_1.maximum == 7
    assert pytest.approx([30.0]) == enriched.sequenceParameters.TR
    assert pytest.approx([5.0]) == enriched.sequenceParameters.TE
    reparsed = ismrmrd.xsd.CreateFromDocument(ismrmrd.xsd.ToXML(enriched))
    space = EncodingSpace.from_header(reparsed)
    assert space.loops == ("slice",)
    assert space.phase_encodes == 8


def stack_of_slices(tmp_path, positions=(-0.005, 0.0, 0.005), slices=3, **labels):
    """Two lines of each of ``slices`` slices, the design stating a stack of them as pypulseqpp's 2D sequences do."""
    seq = pp.Sequence(pp.Opts())
    for slc in range(slices):
        for lin in range(2):
            add_readout(
                seq,
                pp.make_label("SLC", "SET", slc),
                pp.make_label("LIN", "SET", lin),
                *(pp.make_label(name, "SET", value) for name, value in labels.items()),
            )
    seq.set_definition("Matrix", [SAMPLES, 2, slices])
    seq.set_definition("FOV", [0.22, 0.22, 0.012])
    if positions:
        seq.set_definition("SlicePositions", list(positions))
    return written(seq, tmp_path)


def test_the_slices_of_a_2d_design_reach_the_reconstruction_as_slices_not_partitions():
    table = fixture("gre_2d_3sl.seq")
    enriched = header()
    enrich_header(enriched, table)
    received = acquisitions(table)
    for index, acquisition in enumerate(received):
        enrich_acquisition(acquisition, table, index)

    space = EncodingSpace.from_header(enriched, loops=("average",))
    assert space.partitions == 1
    assert space.axes == ("coil", "phase_encode", "readout")
    labels = reference("gre_2d_3sl.seq").evaluate_labels(evolution="adc")
    assert [a.idx.slice for a in received] == labels["SLC"].tolist()
    assert {a.idx.kspace_encode_step_2 for a in received} == {0}


def test_a_stack_without_a_slice_thickness_shares_its_field_of_view_among_its_slices(
    tmp_path,
):
    encoding = enriched_encoding(stack_of_slices(tmp_path))

    assert encoding.encodedSpace.matrixSize.z == 1
    assert encoding.reconSpace.fieldOfView_mm.z == pytest.approx(4.0)


def test_slices_without_slice_positions_are_still_a_stack(tmp_path):
    table = stack_of_slices(tmp_path, positions=())

    assert enriched_encoding(table).encodedSpace.matrixSize.z == 1
    assert not table.slice_offset_m.any()


def test_a_design_that_encodes_partitions_keeps_its_matrix_along_z(tmp_path):
    table = stack_of_slices(tmp_path, positions=(), PAR=1)

    assert enriched_encoding(table).encodedSpace.matrixSize.z == 3


def test_each_readout_of_a_stack_is_positioned_at_its_slice_along_slice_dir(tmp_path):
    table = stack_of_slices(tmp_path)
    angle = np.deg2rad(20.0)
    normal = (0.0, -np.sin(angle), np.cos(angle))
    centre = (1.0, 2.0, 3.0)

    received = acquisitions(table)
    for index, acquisition in enumerate(received):
        acquisition.position[:] = centre
        acquisition.slice_dir[:] = normal
        enrich_acquisition(acquisition, table, index)

    for acquisition in received:
        offset_mm = 5.0 * (acquisition.idx.slice - 1)
        np.testing.assert_allclose(
            acquisition.position,
            np.add(centre, offset_mm * np.asarray(normal)),
            atol=1e-5,
        )


def test_the_reconstruction_grid_is_centred_half_a_voxel_from_an_fft_one(tmp_path):
    """Voxel n // 2 lies FOV / (2 n) past the field-of-view centre along an even axis."""
    table = stack_of_slices(tmp_path)
    space = table.spaces[int(table.encoding_space[0])]
    expected_mm = [
        fov / (2 * n) if n > 1 and n % 2 == 0 else 0.0
        for fov, n in zip(space.fov_mm, space.matrix, strict=True)
    ]
    assert any(expected_mm[:2])

    acquisition = acquisitions(table)[0]
    acquisition.read_dir[:] = (0.0, 1.0, 0.0)
    acquisition.phase_dir[:] = (1.0, 0.0, 0.0)
    acquisition.slice_dir[:] = (0.0, 0.0, 1.0)
    enrich_acquisition(acquisition, table, 0)

    np.testing.assert_allclose(
        np.asarray(acquisition.position)[:2],
        (expected_mm[1], expected_mm[0]),
        atol=1e-5,
    )


def test_a_slice_counter_beyond_the_slice_positions_is_refused(tmp_path):
    with pytest.raises(ValueError, match="SlicePositions"):
        stack_of_slices(tmp_path, positions=(-0.005, 0.005))


def test_the_header_lists_every_flip_angle_the_sequence_plays():
    seq = reference("gre_2d_3sl.seq")
    measured = sorted({round(a, 3) for a in seq.test_report_dict()["flip_angles_deg"]})
    enriched = header()
    enrich_header(enriched, fixture("gre_2d_3sl.seq"))
    assert pytest.approx(measured) == enriched.sequenceParameters.flipAngle_deg


def test_the_header_centres_k_space_where_the_design_puts_its_centre(tmp_path):
    from pypulseqpp.sequences.sequence.gre3D_sequence import gre3d

    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    enriched = header()
    enrich_header(enriched, designed(tmp_path, gre3d(system, n_x=32, n_y=16, n_z=8)))
    limits = enriched.encoding[0].encodingLimits
    line, partition = limits.kspace_encoding_step_1, limits.kspace_encoding_step_2
    assert (line.maximum, line.center) == (15, 8)
    assert (partition.maximum, partition.center) == (7, 4)


def test_the_limits_start_at_the_first_counter_a_scan_plays(tmp_path):
    seq = pp.Sequence(pp.Opts())
    for lin in range(2, 6):
        add_readout(seq, pp.make_label("LIN", "SET", lin))

    limits = enriched_encoding(written(seq, tmp_path)).encodingLimits

    line = limits.kspace_encoding_step_1
    assert (line.minimum, line.maximum) == (2, 5)
    assert (limits.slice.minimum, limits.slice.maximum) == (0, 0)


def test_the_limits_centre_is_the_centre_line_the_sequence_defines(tmp_path):
    seq = pp.Sequence(pp.Opts())
    seq.set_definition("kSpaceCenterLine", 5)
    for lin in range(2, 8):
        add_readout(seq, pp.make_label("LIN", "SET", lin))

    limits = enriched_encoding(written(seq, tmp_path)).encodingLimits

    assert limits.kspace_encoding_step_1.center == 5


@pytest.mark.parametrize(
    ("lines", "centre"),
    [(range(8), 4), (range(2, 6), 4), (range(5), 2), (range(3, 6), 4)],
)
def test_the_limits_centre_is_the_middle_of_the_lines_when_the_sequence_defines_none(
    tmp_path, lines, centre
):
    seq = pp.Sequence(pp.Opts())
    for lin in lines:
        add_readout(seq, pp.make_label("LIN", "SET", lin))

    limits = enriched_encoding(written(seq, tmp_path)).encodingLimits

    assert limits.kspace_encoding_step_1.center == centre


@pytest.mark.parametrize(
    ("options", "samples"),
    [
        ({}, 64),
        ({"partial_fourier_x": 0.75}, 64),
        ({"readout_oversampling": 1.0}, 32),
    ],
)
def test_the_encoded_readout_is_the_full_echo_with_its_oversampling(
    tmp_path, options, samples
):
    from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d

    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=170, slew_unit="T/m/s")
    seq = gre2d(system, fov_x=0.22, fov_y=0.22, n_x=32, n_y=16, **options)

    encoding = enriched_encoding(designed(tmp_path, seq))

    encoded, recon = encoding.encodedSpace, encoding.reconSpace
    assert (encoded.matrixSize.x, encoded.matrixSize.y) == (samples, 16)
    assert (recon.matrixSize.x, recon.matrixSize.y) == (32, 16)
    assert encoded.fieldOfView_mm.x == pytest.approx(220.0 * samples / 32)
    assert recon.fieldOfView_mm.x == pytest.approx(220.0)
    assert encoded.fieldOfView_mm.y == recon.fieldOfView_mm.y == pytest.approx(220.0)


@pytest.mark.parametrize("fraction", [0.25, 0.75])
def test_the_full_echo_of_a_partial_echo_has_as_many_samples_on_each_side_as_its_longer_side(
    tmp_path, fraction
):
    seq = pp.Sequence(pp.Opts())
    seq.set_definition("Matrix", [SAMPLES, 1, 1])
    seq.set_definition("FOV", [0.2, 0.2, 0.005])
    add_partial_readout(seq, fraction)
    table = written(seq, tmp_path)
    samples, echo = int(table.num_samples[0]), int(table.center_sample[0])
    full = 2 * max(echo, samples - echo)

    encoding = enriched_encoding(table)

    assert echo != samples // 2
    assert full > samples
    assert table.spaces[0].readout_samples == full
    assert encoding.encodedSpace.matrixSize.x == full
    assert encoding.encodedSpace.fieldOfView_mm.x == pytest.approx(
        200.0 * full / SAMPLES
    )
    assert encoding.reconSpace.matrixSize.x == SAMPLES


def test_a_reversed_readout_is_counted_from_its_end():
    """The echo of a reversed readout is at the mirror image of the forward readouts' echo: sample 15 of 32 against 16."""
    table = fixture("epi_2d_main.seq")

    assert has(table, AcquisitionFlag.IS_REVERSE).any()
    assert set(table.center_sample.tolist()) == {15, 16}
    assert table.spaces[0].readout_samples == 32


def test_a_non_cartesian_space_keeps_its_matrix_and_field_of_view_along_the_readout():
    table = fixture("mprage_stack_of_spirals_3d.seq")

    encoding = enriched_encoding(table)

    assert table.spaces[0].readout_samples is None
    for space in (encoding.encodedSpace, encoding.reconSpace):
        assert space.matrixSize.x == 32
        assert space.fieldOfView_mm.x == pytest.approx(220.0)


def test_an_acquisition_shorter_than_its_row_is_refused():
    table = fixture("gre_2d_3sl.seq")
    samples = np.ones((2, int(table.num_samples[0]) - 1), np.complex64)
    with pytest.raises(ValueError, match="samples"):
        enrich_acquisition(ismrmrd.Acquisition.from_array(samples), table, 0)


def test_a_readout_padded_to_the_frame_is_cut_to_its_own_samples():
    table = fixture("gre_2d_3sl.seq")
    count = int(table.num_samples[0])
    samples = np.zeros((2, count + 7), np.complex64)
    samples[:, :count] = 1.0
    acquisition = ismrmrd.Acquisition.from_array(samples)
    enrich_acquisition(acquisition, table, 0)
    assert int(acquisition.number_of_samples) == count
    assert np.abs(np.asarray(acquisition.data)).min() > 0.0


def curving(system=None):
    """A sequence whose one readout plays under a gradient that does not hold one value."""
    system = system or pp.Opts(B0=3.0)
    seq = pp.Sequence(system)
    samples = 64
    waveform = 2.0e4 * np.sin(2 * np.pi * np.arange(samples) / samples)
    seq.add_block(
        pp.make_arbitrary_grad("x", waveform=waveform, system=system),
        pp.make_adc(num_samples=samples, dwell=4e-6),
    )
    return seq


def read_at(seq, tmp_path, shift_m):
    path = tmp_path / "synthetic.seq"
    seq.write(path)
    return SequenceTable.read(path, fov_offset_m=shift_m)


def test_a_curving_readout_carries_the_phase_its_receiver_cannot_apply(tmp_path):
    """A shifted field of view curves the phase of a readout whose gradient varies.

    Under a gradient that holds one value the shift is a phase and a frequency
    offset, which the receiver applies. Under one that does not, what is left
    is a curve over the readout, and the proxy applies it.
    """
    table = read_at(curving(), tmp_path, (0.04, 0.0, 0.0))
    modulation = table.readout_phase_modulation(0)
    assert modulation is not None
    assert modulation.size == int(table.num_samples[0])
    assert np.ptp(modulation) > 1e-3, "a curving readout's phase should not be flat"

    samples = np.ones((2, int(table.num_samples[0])), np.complex64)
    acquisition = ismrmrd.Acquisition.from_array(samples)
    enrich_acquisition(acquisition, table, 0)
    assert np.allclose(
        np.asarray(acquisition.data), samples * np.exp(1j * modulation), atol=1e-6
    )


def test_the_proxy_curve_is_the_one_the_shift_leaves_beyond_the_receiver_offsets(
    tmp_path,
):
    """Computed from the unshifted design, it equals the modulation TransformFOV stores."""
    shift = (0.04, 0.0, 0.0)
    seq = curving()
    table = read_at(seq, tmp_path, shift)
    moved = pp.TransformFOV(translation=shift, through_rotation=True).apply_to_sequence(
        seq
    )
    stored = np.asarray(moved.get_block(1).adc.phase_modulation)
    difference = np.angle(np.exp(1j * (table.readout_phase_modulation(0) - stored)))
    assert np.abs(difference).max() < 1e-9


def test_a_phase_modulation_the_file_stores_is_not_applied(tmp_path):
    """A file shifted at design time carries its curve there; the proxy applies only its own."""
    seq = curving()
    pp.TransformFOV(
        translation=(0.04, 0.0, 0.0), through_rotation=True
    ).apply_to_sequence(seq, in_place=True)
    assert np.ptp(np.asarray(seq.get_block(1).adc.phase_modulation)) > 1e-3
    table = read_at(seq, tmp_path, (0.0, 0.0, 0.0))
    assert table.readout_phase_modulation(0) is None


def test_an_unmoved_readout_arrives_as_it_was_received(tmp_path):
    """Nothing is applied where the field of view was not moved."""
    table = read_at(curving(), tmp_path, (0.0, 0.0, 0.0))
    assert table.readout_phase_modulation(0) is None

    samples = (np.arange(64, dtype=np.complex64) + 1j).reshape(1, 64)
    acquisition = ismrmrd.Acquisition.from_array(samples)
    enrich_acquisition(acquisition, table, 0)
    assert np.array_equal(np.asarray(acquisition.data), samples)


def test_a_steady_readout_needs_no_curve(tmp_path):
    """A gradient holding one value across the readout leaves nothing over."""
    system = pp.Opts(B0=3.0)
    seq = pp.Sequence(system)
    readout = pp.make_trapezoid("x", flat_area=2000, flat_time=2.56e-3, system=system)
    seq.add_block(
        readout,
        pp.make_adc(num_samples=64, duration=2.56e-3, delay=readout.rise_time),
    )
    assert read_at(seq, tmp_path, (0.04, 0.0, 0.0)).readout_phase_modulation(0) is None


def test_the_header_states_the_shift_in_millimetres_along_read_phase_and_slice():
    stated = header()
    stated.userParameters = ismrmrd.xsd.userParametersType(
        userParameterString=[
            ismrmrd.xsd.userParameterStringType(name="fov_offset_mm", value="20 -12 5")
        ]
    )
    assert header_fov_offset_m(stated) == pytest.approx((0.02, -0.012, 0.005))
    assert header_fov_offset_m(header()) is None


def test_a_stated_position_away_from_the_converted_shift_adds_its_whole_phase():
    path = FIXTURES / "mprage_stack_of_spirals_3d.seq"
    shift = np.array([0.02, -0.012, 0.005])
    moved = np.array([0.003, 0.001, -0.002])
    converted = SequenceTable.read(path, fov_offset_m=tuple(shift))
    unshifted = SequenceTable.read(path)
    moving = [
        i
        for i in range(len(converted))
        if converted.readout_phase_modulation(i) is not None
    ]
    assert moving
    for index in moving[:20]:
        k = converted.readout_k(index)
        np.testing.assert_allclose(
            converted.readout_phase_modulation(index, tuple(shift)),
            converted.readout_phase_modulation(index),
        )
        np.testing.assert_allclose(
            converted.readout_phase_modulation(index, tuple(shift + moved)),
            converted.readout_phase_modulation(index) + 2 * np.pi * (moved @ k),
            atol=1e-9,
        )
        np.testing.assert_allclose(
            unshifted.readout_phase_modulation(index, tuple(shift)),
            2 * np.pi * (shift @ k),
            atol=1e-9,
        )


def designed_with_table(tmp_path, contents):
    path = tmp_path / "table7.dat"
    path.write_text(contents)
    seq = pp.Sequence()
    add_readout(seq)
    pp.io.set_diffusion_table(seq, path, b_value=1000.0, directions=3)
    return seq, path


def test_the_header_states_the_diffusion_table_its_design_names(tmp_path):
    seq, _ = designed_with_table(tmp_path, "3\n0 0 0\n1 0 0\n0 0.5 0\n")
    enriched = header()
    enrich_header(enriched, written(seq, tmp_path))
    b, g = diffusion_table(enriched)
    np.testing.assert_allclose(b, [0.0, 1000.0, 250.0])
    np.testing.assert_allclose(g, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])


def test_a_design_whose_table_cannot_be_read_enriches_without_one(tmp_path, caplog):
    seq, path = designed_with_table(tmp_path, "3\n0 0 0\n1 0 0\n0 0.5 0\n")
    table = written(seq, tmp_path)
    path.unlink()
    unreadable = written(seq, tmp_path)
    enriched = header()
    enrich_header(enriched, unreadable)
    assert table.diffusion is not None
    assert unreadable.diffusion is None
    assert diffusion_table(enriched) is None
    assert "diffusion table" in caplog.text


def test_recon_parameters_a_sequence_states_reach_the_header_as_user_strings(
    tmp_path,
):
    from pulserver.design import set_recon_parameters
    from pulserver.mrd import user_parameter

    seq = pp.Sequence(pp.Opts())
    seq.set_definition("Matrix", [32, 3, 1])
    for lin in range(3):
        add_readout(seq, pp.make_label("LIN", "SET", lin))
    set_recon_parameters(seq, QsmAnatomy=1, Lambda=2.5)
    table = written(seq, tmp_path)
    assert table.recon_parameters == {"QsmAnatomy": "1", "Lambda": "2.5"}
    enriched = header()
    enrich_header(enriched, table)
    assert user_parameter(enriched, "QsmAnatomy") == "1"
    assert user_parameter(enriched, "Lambda") == "2.5"


def test_a_sequence_without_recon_parameters_adds_none_to_the_header(tmp_path):
    from pulserver.mrd import user_parameter

    table = fixture("gre_2d_3sl.seq")
    assert table.recon_parameters == {}
    enriched = header()
    enrich_header(enriched, table)
    assert user_parameter(enriched, "ReconParameters") is None


def _defined(seq, **definitions):
    for key, value in definitions.items():
        seq.set_definition(key=key, value=value)
    return seq


def test_the_main_sequence_not_a_prescan_states_the_sequence_parameters(tmp_path):
    # A gradient-echo calibration ahead of an EPI: its short TE and TR must not
    # annotate the images.
    calibration = _defined(pp.Sequence(pp.Opts()), TE=2.9e-3, TR=6.4e-3)
    add_readout(calibration)
    main = _defined(pp.Sequence(pp.Opts()), TE=18.2e-3, TR=0.25)
    add_readout(main)

    enriched = header()
    enrich_header(enriched, designed(tmp_path, [calibration, main]))

    assert pytest.approx([250.0]) == enriched.sequenceParameters.TR
    assert pytest.approx([18.2]) == enriched.sequenceParameters.TE


def test_a_parameter_the_main_sequence_does_not_state_is_taken_from_the_chain(
    tmp_path,
):
    calibration = _defined(pp.Sequence(pp.Opts()), TE=2.9e-3, TR=6.4e-3, TI=0.9)
    add_readout(calibration)
    main = _defined(pp.Sequence(pp.Opts()), TE=18.2e-3, TR=0.25)
    add_readout(main)

    enriched = header()
    enrich_header(enriched, designed(tmp_path, [calibration, main]))

    assert pytest.approx([900.0]) == enriched.sequenceParameters.TI


def test_a_readout_on_an_arbitrary_ramped_gradient_is_ramp_sampled_from_its_trajectory(
    tmp_path,
):
    system = pp.Opts()
    seq = pp.Sequence(system)
    rise, flat = 100e-6, 200e-6
    lobe = pp.make_extended_trapezoid(
        "x",
        times=np.array([0.0, rise, rise + flat, 2 * rise + flat]),
        amplitudes=np.array([0.0, 4e5, 4e5, 0.0]),
        system=system,
    )
    seq.add_block(
        pp.make_trapezoid("x", area=-0.5 * 4e5 * (rise + flat), system=system)
    )
    seq.add_block(
        lobe, pp.make_adc(num_samples=40, duration=2 * rise + flat, system=system)
    )
    seq.set_definition("Matrix", [32, 1, 1])
    seq.set_definition("FOV", [0.2, 0.2, 0.005])

    assert written(seq, tmp_path).spaces[0].ramp_sampled


def test_a_navigator_without_geometry_of_its_own_is_on_the_grid_of_the_lines_it_navigates(
    tmp_path,
):
    *_, seq = sequences.epi2D_sequence(n_x=32, n_y=16, n_dummy=0, navigator_lines=3)
    table = written(seq, tmp_path)
    navigator = int(
        np.flatnonzero(
            table.flags & np.uint64(AcquisitionFlag.IS_NAVIGATION_DATA.value)
        )[0]
    )
    imaging = int(np.flatnonzero(table.encoding_space == 0)[0])

    assert table.spaces[int(table.encoding_space[navigator])].navigator
    np.testing.assert_array_equal(
        table.grid_offset_m(navigator), table.grid_offset_m(imaging)
    )
    assert table.grid_offset_m(imaging).any()


def test_a_multiband_group_is_a_partition_volume_one_band_gap_deep_per_band_centred_on_its_bands(
    tmp_path,
):
    *_, seq = sequences.epi2D_sequence(
        n_x=32, n_y=16, n_slices=4, multiband=2, n_dummy=0, slice_spacing=1e-3
    )
    table = written(seq, tmp_path)
    positions = np.asarray(seq.get_definition("SlicePositions"), dtype=float)
    groups = positions.size // 2
    gap = abs(positions[groups] - positions[0])
    imaging = np.flatnonzero(
        (table.encoding_space == 0)
        & ~(table.flags & np.uint64(AcquisitionFlag.IS_NAVIGATION_DATA.value)).astype(
            bool
        )
    )
    space = table.spaces[0]
    centres = positions.reshape(2, groups).mean(axis=0)
    slices = table.counters["SLC"][imaging]

    assert space.matrix[2] == 2
    assert space.fov_mm[2] == pytest.approx(1e3 * 2 * gap)
    np.testing.assert_allclose(table.slice_offset_m[imaging], centres[slices])


def test_a_stack_excited_one_slice_at_a_time_keeps_one_slice_per_space(tmp_path):
    *_, seq = sequences.epi2D_sequence(n_x=32, n_y=16, n_slices=4, n_dummy=0)
    table = written(seq, tmp_path)
    imaging = np.flatnonzero(table.encoding_space == 0)
    positions = np.asarray(seq.get_definition("SlicePositions"), dtype=float)

    assert table.spaces[0].matrix[2] == 1
    np.testing.assert_allclose(
        table.slice_offset_m[imaging], positions[table.counters["SLC"][imaging]]
    )


@pytest.mark.parametrize(
    ("lines", "segments", "expected"),
    [
        ([0, 3, 6, 9], [0, 0, 0, 0], 3.0),
        ([0, 2, 4, 6], [0, 1, 0, 1], 2.0),
        ([0, 1, 2, 3], [0, 0, 0, 0], 1.0),
    ],
)
def test_the_acceleration_per_solve_is_the_line_step_of_all_shots_together(
    tmp_path, lines, segments, expected
):
    from pulserver.proxy._enrich import acceleration_per_solve

    seq = pp.Sequence(pp.Opts())
    for lin, seg in zip(lines, segments, strict=True):
        add_readout(
            seq,
            pp.make_label("LIN", "SET", lin),
            pp.make_label("SEG", "SET", seg),
        )

    assert acceleration_per_solve(written(seq, tmp_path)) == expected


@pytest.mark.parametrize(
    ("caipi", "expected"),
    [(False, 8.0), (True, 8.0)],
)
def test_a_slab_at_r_4_by_2_is_accelerated_8_fold_with_or_without_a_caipi_shift(
    tmp_path, caipi, expected
):
    from pulserver.proxy._enrich import acceleration_per_solve

    seq = pp.Sequence(pp.Opts())
    for step, lin in enumerate(range(0, 16, 4)):
        for par in range(0, 4, 2):
            par = par + (step % 2 if caipi else 0)
            add_readout(
                seq,
                pp.make_label("LIN", "SET", lin),
                pp.make_label("PAR", "SET", par),
            )

    assert acceleration_per_solve(written(seq, tmp_path)) == expected


def test_the_header_states_the_acceleration_per_solve_of_the_main_sequence(tmp_path):
    from pulserver.mrd import user_parameter
    from pulserver.mrd._metadata import ACCELERATION_PER_SOLVE

    seq = pp.Sequence(pp.Opts())
    for lin in (0, 3, 6, 9):
        add_readout(seq, pp.make_label("LIN", "SET", lin))
    enriched = header()

    enrich_header(enriched, written(seq, tmp_path))

    assert float(user_parameter(enriched, ACCELERATION_PER_SOLVE)) == 3.0


@pytest.mark.parametrize(
    ("written_partitions", "encoded"),
    [(range(6), 6), (range(4), 4), (range(1, 4), 4), (range(2, 5), 6)],
)
def test_the_encoded_partitions_reach_from_zero_to_twice_the_centre_or_the_last_written(
    tmp_path, written_partitions, encoded
):
    seq = pp.Sequence(pp.Opts())
    seq.set_definition("Matrix", [SAMPLES, 1, 4])
    seq.set_definition("FOV", [0.2, 0.2, 0.02])
    seq.set_definition("kSpaceCenterPartition", encoded // 2)
    for partition in written_partitions:
        add_partial_readout(seq, 0.5, pp.make_label("PAR", "SET", partition))
    table = written(seq, tmp_path)

    encoding = enriched_encoding(table)

    assert table.spaces[0].partitions == encoded
    assert encoding.encodedSpace.matrixSize.z == encoded
    assert encoding.encodedSpace.fieldOfView_mm.z == pytest.approx(20.0 * encoded / 4)
    assert encoding.reconSpace.matrixSize.z == 4
    assert encoding.reconSpace.fieldOfView_mm.z == pytest.approx(20.0)
