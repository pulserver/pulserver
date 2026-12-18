"""The EPI reconstruction's per-readout steps, against readouts simulated here."""

from types import SimpleNamespace

import numpy as np
import pytest

from pulserver.mrd import AcquisitionFlag
from pulserver.recon._buffers import ReconData
from pulserver.recon.handlers.epi2d import (
    EpiPhaseCorrection,
    RampSampling,
    _on_plane,
    _pair_navigator_scale,
)
from pulserver.recon.handlers.epi3d import _polarity_of

pytest.importorskip("bartorch")

COLUMNS, FOV = 32, 0.2


def _acquisition(flags=0, traj=None, space=0, set_=0):
    return SimpleNamespace(
        flags=int(getattr(flags, "value", flags)),
        traj=traj,
        encoding_space_ref=space,
        idx=SimpleNamespace(set=set_),
    )


def _object():
    x = np.arange(COLUMNS) - COLUMNS // 2
    return np.exp(-((x / 5.0) ** 2)) * np.exp(0.3j * x / COLUMNS)


def _sampled(positions):
    """The readout of :func:`_object` at ``positions``, in cycles per pixel."""
    x = np.arange(COLUMNS) - COLUMNS // 2
    return np.exp(-2j * np.pi * np.outer(positions, x)) @ _object()


def test_a_ramp_sampled_readout_is_resampled_onto_the_readout_grid():
    # Twofold oversampled and denser on the ramps, as a trapezoid reads it.
    u = np.linspace(-1, 1, 2 * COLUMNS)
    positions = 0.5 * np.sin(0.5 * np.pi * u)
    gadget = RampSampling()
    gadget.geometry, gadget.operators = [(COLUMNS, FOV)], {}

    for order in (slice(None), slice(None, None, -1)):
        traj = (positions[order] * COLUMNS / FOV)[:, None]
        out = gadget(_acquisition(traj=traj), _sampled(positions[order])[None])

        grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
        np.testing.assert_allclose(out[0], _sampled(grid)[order], atol=1e-3)


def test_the_ramp_operator_resamples_as_the_gadget_does_and_leaves_the_readout_header():
    u = np.linspace(-1, 1, 2 * COLUMNS)
    positions = 0.5 * np.sin(0.5 * np.pi * u)
    gadget = RampSampling()
    gadget.geometry, gadget.operators = [(COLUMNS, FOV)], {}

    for order, reversed_ in ((slice(None), False), (slice(None, None, -1), True)):
        traj = (positions[order] * COLUMNS / FOV)[:, None]
        acquisition = _acquisition(traj=traj)
        acquisition.center_sample, acquisition.discard_pre = 2 * COLUMNS // 2, 0
        acquisition.discard_post = 0
        header = (
            acquisition.center_sample,
            acquisition.discard_pre,
            acquisition.discard_post,
        )
        data = _sampled(positions[order])[None]
        matrix, reverse = gadget.operator(acquisition, data.shape[-1])

        assert reverse is reversed_
        assert (
            acquisition.center_sample,
            acquisition.discard_pre,
            acquisition.discard_post,
        ) == header
        np.testing.assert_allclose(data @ matrix, gadget(acquisition, data), atol=1e-6)


def test_an_epi_with_additional_adc_samples_reconstructs_the_prescribed_readout_grid():
    import pypulseqpp as pp
    from pypulseqpp import sequences

    system = pp.Opts(
        max_slew=50.0,
        slew_unit="T/m/s",
        grad_raster_time=4e-6,
        block_duration_raster=4e-6,
    )
    exc = sequences.SpatialSelectiveExcitation(system, 30.0, 0.005)
    epi = sequences.EpiReadout2D(
        system,
        exc.rf,
        exc.gz,
        exc.gz_reph,
        fov=FOV,
        matrix=(COLUMNS, 4),
        oversampling=2.0,
        readout_bandwidth_hz=500e3,
    )
    positions = (
        np.asarray(epi.calculate_kspace()[0])[0, : epi.n_samples] * FOV / COLUMNS
    )
    gadget = _ramp_gadget()

    assert epi.n_samples > 2 * COLUMNS
    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    for order in (slice(None), slice(None, None, -1)):
        acquisition = _acquisition(traj=(positions[order] * COLUMNS / FOV)[:, None])
        out = gadget(acquisition, _sampled(positions[order])[None])

        assert out.shape == (1, COLUMNS)
        np.testing.assert_allclose(out[0], _sampled(grid)[order], atol=1e-3)


def test_the_navigator_phase_is_removed_from_the_reversed_readouts():
    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    line = _sampled(grid)
    u = np.linspace(-1, 1, COLUMNS)

    def hybrid(data, inverse):
        transform = np.fft.ifft if inverse else np.fft.fft
        return np.fft.fftshift(transform(np.fft.ifftshift(data)))

    reversed_line = hybrid(hybrid(line, True) * np.exp(1j * (0.4 + 0.8 * u)), False)
    reversed_line = reversed_line[::-1][None]
    forward, backward = AcquisitionFlag(0), AcquisitionFlag.IS_REVERSE
    nav = AcquisitionFlag.IS_NAVIGATION_DATA
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))

    for flags, data in (
        (forward, line[None]),
        (backward, reversed_line),
        (forward, line[None]),
    ):
        assert gadget(_acquisition(flags | nav), data) is None
    corrected = gadget(_acquisition(backward), reversed_line)

    np.testing.assert_allclose(corrected[0], line, atol=1e-4 * np.abs(line).max())


def _hybrid(data, inverse):
    transform = np.fft.ifft if inverse else np.fft.fft
    return np.fft.fftshift(transform(np.fft.ifftshift(data)))


def _phased(line, constant, linear):
    """``line`` with the phase ``constant + linear * u`` across the readout, in hybrid space."""
    u = np.linspace(-1, 1, COLUMNS)
    return _hybrid(_hybrid(line, True) * np.exp(1j * (constant + linear * u)), False)


def _excitation(gadget, constant, linear, echo_scale=1.0, set_=0):
    """Read one excitation's three-line navigator, in an encoding space of its own, carrying the phase ``constant + linear * u``, and a forward and a reversed imaging line carrying ``echo_scale`` times it; return the two imaging lines as corrected."""
    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    navigator = _phased(_sampled(grid), constant, linear)
    line = _phased(_sampled(grid), echo_scale * constant, echo_scale * linear)
    forward, backward = AcquisitionFlag(0), AcquisitionFlag.IS_REVERSE
    nav = AcquisitionFlag.IS_NAVIGATION_DATA
    for flags, data in (
        (forward, navigator[None]),
        (backward, navigator[::-1][None]),
        (forward, navigator[None]),
    ):
        assert gadget(_acquisition(flags | nav, space=1, set_=set_), data) is None
    return (
        gadget(_acquisition(forward, set_=set_), line[None])[0],
        gadget(_acquisition(backward, set_=set_), line[::-1][None])[0],
    )


def test_the_log_says_when_excitation_phases_are_fitted(caplog):
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    gadget.slabs = {0}

    with caplog.at_level("INFO", logger="pulserver.recon"):
        _excitation(gadget, 0.0, 0.0)

    assert "fitted to its navigator" in caplog.text


@pytest.mark.parametrize("slab", [True, False])
def test_each_slab_excitation_has_its_navigator_phase_removed_from_every_readout(
    slab,
):
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    gadget.slabs = {0} if slab else set()
    first = _excitation(gadget, 0.0, 0.0)

    later = _excitation(gadget, 0.7, -0.5)

    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    expected = first if slab else [_phased(_sampled(grid), 0.7, -0.5)] * 2
    scale = np.abs(first[0]).max()
    for got, want in zip(later, expected, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-4 * scale)


def _timed_header(train, navigator, **stated):
    strings = [
        SimpleNamespace(name="TrainEchoTime", value=str(train)),
        SimpleNamespace(name="NavigatorEchoTime", value=str(navigator)),
        *(SimpleNamespace(name=k, value=str(v)) for k, v in stated.items()),
    ]
    return SimpleNamespace(
        encoding=(),
        userParameters=SimpleNamespace(
            userParameterLong=[], userParameterDouble=[], userParameterString=strings
        ),
    )


def test_a_slab_excitation_phase_is_scaled_from_the_navigator_echo_time_to_the_train():
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=_timed_header(0.025, 0.005)))
    gadget.slabs = {0}
    first = _excitation(gadget, 0.0, 0.0)

    later = _excitation(gadget, 0.3, -0.1, echo_scale=5.0)

    scale = np.abs(first[0]).max()
    for got, want in zip(later, first, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-4 * scale)


@pytest.mark.parametrize("spin_echo", [False, True])
def test_a_field_pair_excitation_phase_is_removed_at_the_pair_echo_unless_a_spin_echo_refocuses_it(
    spin_echo,
):
    from pulserver.recon.handlers.epi2d import FIELD_PAIR_SETS

    header = _timed_header(
        0.025,
        0.005,
        FieldPairEchoTime=0.04,
        FieldPairNavigatorEchoTime=0.01,
        FieldPairSpinEcho=int(spin_echo),
    )
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=header))
    gadget.slabs = set()
    pair = FIELD_PAIR_SETS[0]
    first = _excitation(gadget, 0.0, 0.0, set_=pair)

    later = _excitation(gadget, 0.3, -0.1, echo_scale=4.0, set_=pair)

    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    left = [_phased(_sampled(grid), 1.2, -0.4)] * 2
    scale = np.abs(first[0]).max()
    for got, want in zip(later, left if spin_echo else first, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-4 * scale)


def test_the_excitation_phase_is_left_when_it_is_not_asked_for():
    gadget = EpiPhaseCorrection(excitation_phase=False)
    gadget.startup(SimpleNamespace(header=None))
    gadget.slabs = {0}
    _excitation(gadget, 0.0, 0.0)

    later = _excitation(gadget, 0.7, -0.5)

    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    np.testing.assert_allclose(later[0], _phased(_sampled(grid), 0.7, -0.5), atol=1e-4)


def _ramp_positions():
    """Twofold oversampled positions, denser on the ramps, in cycles per pixel."""
    u = np.linspace(-1, 1, 2 * COLUMNS)
    return 0.5 * np.sin(0.5 * np.pi * u)


def _ramp_gadget():
    gadget = RampSampling()
    gadget.geometry, gadget.operators = [(COLUMNS, FOV)], {}
    return gadget


def test_a_resampled_readout_is_a_full_echo_of_the_readout_grid():
    positions = _ramp_positions()
    acquisition = _acquisition(traj=(positions * COLUMNS / FOV)[:, None])
    acquisition.center_sample = 3
    acquisition.discard_pre, acquisition.discard_post = 2, 1

    out = _ramp_gadget()(acquisition, _sampled(positions)[None])

    assert out.shape == (1, COLUMNS)
    assert acquisition.center_sample == COLUMNS // 2
    assert (acquisition.discard_pre, acquisition.discard_post) == (0, 0)


def test_a_reversed_readout_is_resampled_with_the_grid_centre_counted_from_its_end():
    positions = _ramp_positions()[::-1]
    acquisition = _acquisition(
        AcquisitionFlag.IS_REVERSE, traj=(positions * COLUMNS / FOV)[:, None]
    )

    _ramp_gadget()(acquisition, _sampled(positions)[None])

    assert acquisition.center_sample == COLUMNS - 1 - COLUMNS // 2


def test_flipping_a_reversed_readout_mirrors_its_echo_and_its_discards():
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    acquisition = _acquisition(AcquisitionFlag.IS_REVERSE)
    acquisition.center_sample = 10
    acquisition.discard_pre, acquisition.discard_post = 4, 2

    gadget(acquisition, np.ones((1, COLUMNS), dtype=complex))

    assert acquisition.center_sample == COLUMNS - 1 - 10
    assert (acquisition.discard_pre, acquisition.discard_post) == (2, 4)


def test_a_forward_readout_keeps_its_echo_and_its_discards():
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    acquisition = _acquisition()
    acquisition.center_sample = 10
    acquisition.discard_pre, acquisition.discard_post = 4, 2

    gadget(acquisition, np.ones((1, COLUMNS), dtype=complex))

    assert acquisition.center_sample == 10
    assert (acquisition.discard_pre, acquisition.discard_post) == (4, 2)


def test_forward_and_reversed_lines_leave_the_gadgets_in_one_direction_with_one_echo():
    positions = _ramp_positions()
    ramp = _ramp_gadget()
    correction = EpiPhaseCorrection()
    correction.startup(SimpleNamespace(header=None))
    lines = []
    for flags, order in (
        (AcquisitionFlag(0), slice(None)),
        (AcquisitionFlag.IS_REVERSE, slice(None, None, -1)),
    ):
        acquisition = _acquisition(
            flags, traj=(positions[order] * COLUMNS / FOV)[:, None]
        )
        data = correction(
            acquisition, ramp(acquisition, _sampled(positions[order])[None])
        )
        lines.append((acquisition.center_sample, data[0]))

    assert [echo for echo, _ in lines] == [COLUMNS // 2, COLUMNS // 2]
    np.testing.assert_allclose(lines[1][1], lines[0][1], atol=1e-3)


class _Correction:
    """Stands in for bartorch's susceptibility estimate: records what it is given and returns a field displacing a slice by one voxel, and the k-th slice of a volume's last axis by k voxels."""

    def __init__(self):
        self.calls = []
        self.smoothness = []
        self.blip_up = []
        self.jacobian = []
        self.prealign = []

    def __call__(
        self,
        blip_up,
        blip_down,
        *,
        voxel_size,
        phase_encoding_axis,
        alpha=None,
        device=None,
        prealign=True,
        **jacobian,
    ):
        import torch

        self.prealign.append(prealign)
        self.calls.append((tuple(blip_up.shape), voxel_size, phase_encoding_axis))
        self.smoothness.append(alpha)
        self.jacobian.append(jacobian)
        self.blip_up.append(blip_up.numpy().copy())
        shape = list(blip_up.shape)
        shape[phase_encoding_axis] += 1
        if len(shape) == 2:
            field = torch.full(
                shape, voxel_size[phase_encoding_axis], dtype=torch.float64
            )
            return SimpleNamespace(field_map=field)
        steps = torch.arange(shape[-1], dtype=torch.float64)
        field = (voxel_size[phase_encoding_axis] * steps).expand(shape).clone()
        return SimpleNamespace(field_map=field)


@pytest.fixture
def correction(monkeypatch):
    from bartorch import tools

    stand_in = _Correction()

    def initialize(self, *args, **kwargs):
        self.field_map = stand_in(*args, **kwargs).field_map

    monkeypatch.setattr(tools.SusceptibilityCorrection, "__init__", initialize)
    return stand_in


def _displaced_pair_kspace(offset, gradient, n=48, coils=6, uniform=False):
    """Channel k-space of a smooth object read forward and reversed in a field displacing it by ``offset + gradient * y`` voxels along the phase encode (axis 0), each channel weighted by its receive field at the undistorted position (one channel of unit sensitivity where ``uniform``); and the receive maps."""
    y, x = np.meshgrid(np.arange(n) - n / 2, np.arange(n) - n / 2, indexing="ij")
    density = np.exp(-((y / 14.0) ** 2) - (x / 16.0) ** 2) * (1 + 0.5 * np.cos(x / 3.0))
    angles = 2 * np.pi * np.arange(coils) / coils
    maps = np.stack(
        [
            np.exp(
                -(((y - 30 * np.sin(a)) / 22.0) ** 2)
                - ((x - 30 * np.cos(a)) / 22.0) ** 2
            )
            * np.exp(1j * a)
            for a in angles
        ]
    )
    if uniform:
        maps = np.ones_like(maps[:1])
    rows = np.arange(n, dtype=np.float64)

    def read(sign):
        # A voxel at y is read at y + d(y); the one read at y' sat at
        # (y' - sign * (offset + gradient * c)) / (1 + sign * gradient) about the centre c.
        stretch = 1 + sign * gradient
        source = (rows - n / 2 - sign * offset) / stretch + n / 2
        weighted = maps * density
        out = (
            np.stack(
                [
                    np.stack(
                        [
                            np.interp(source, rows, channel[:, column].real)
                            + 1j * np.interp(source, rows, channel[:, column].imag)
                            for column in range(n)
                        ],
                        axis=1,
                    )
                    for channel in weighted
                ]
            )
            / stretch
        )
        return np.fft.fftshift(
            np.fft.fft2(np.fft.ifftshift(out, axes=(-2, -1)), norm="ortho"),
            axes=(-2, -1),
        )

    return read(1.0)[:, None], read(-1.0)[:, None], maps[:, None]


@pytest.mark.parametrize("offset, gradient", [(1.0, 0.0), (0.0, 0.08), (1.0, 0.06)])
def test_a_fully_encoded_pair_combined_channel_by_channel_reads_the_field_of_a_coil_free_pair(
    offset, gradient
):
    # Maps at the undistorted positions bias the field of a SENSE-combined
    # pair (q43: a uniform 100 Hz read as 3-11 Hz); each channel on its own
    # carries no maps and reads what the object alone, without coils, gives.
    pytest.importorskip("EPI_MRI")
    import bartorch
    import torch

    from pulserver.recon.handlers.epi2d import coil_combined, susceptibility_field

    forward, reversed_, maps = _displaced_pair_kspace(offset, gradient)
    alone = _displaced_pair_kspace(offset, gradient, uniform=True)[:2]
    n = forward.shape[-1]
    inner = slice(n // 4, 3 * n // 4)
    truth = (offset + gradient * (np.arange(n) - n / 2))[inner]

    def field_of(up, down):
        field = susceptibility_field(np.abs(up[0]), np.abs(down[0]), (1.0, 1.0))
        return 0.5 * (field[1:] + field[:-1])[inner, inner].mean(axis=1)

    def sense(kspace):
        return coil_combined(
            torch.from_numpy(kspace.astype(np.complex64)), torch.from_numpy(maps)
        ).numpy()

    def channel_rss(kspace):
        coils = torch.from_numpy(kspace.astype(np.complex64))
        return bartorch.rss(bartorch.ifft(coils, (-1, -2), unitary=True), 0)

    ideal = field_of(*(channel_rss(k).numpy() for k in alone))
    combined = field_of(channel_rss(forward).numpy(), channel_rss(reversed_).numpy())
    biased = field_of(sense(forward), sense(reversed_))

    def error(field):
        return np.sqrt(np.mean((field - ideal) ** 2))

    assert error(combined) < 0.05
    assert error(combined) < error(biased)
    if gradient:
        assert 0.85 < np.polyfit(ideal, combined, 1)[0] < 1.15
    else:
        assert abs(np.median(combined) - np.median(ideal)) < 0.05 * offset
        assert abs(np.median(biased) - np.median(ideal)) > 0.2 * offset
    # HySCO's own reading of the gradient, at the slice smoothness, is what
    # the object alone gives: the combination adds nothing to it.
    assert (
        np.sqrt(np.mean((combined - truth) ** 2))
        <= np.sqrt(np.mean((ideal - truth) ** 2)) + 0.05
    )


def test_a_slice_is_estimated_in_its_plane_its_phase_encode_first(
    correction,
):
    from pulserver.recon.handlers.epi2d import susceptibility_field, undistorted

    image = np.random.default_rng(0).random((6, 8))

    field = susceptibility_field(image, image, (2.0, 3.0))
    corrected = undistorted(image, field, (2.0, 3.0))

    assert correction.calls == [((6, 8), (2.0, 3.0), 0)]
    # Estimated from zero: no uniform pre-alignment by profile correlation.
    assert correction.prealign == [False]
    # A field of one voxel: the image is sampled at x + 1.
    assert field.shape == (7, 8)
    np.testing.assert_allclose(corrected, np.roll(image, -1, axis=0))


def test_a_volume_is_estimated_as_one_its_phase_encode_first_its_end_partitions_repeated(
    correction,
):
    from pulserver.recon.handlers.epi2d import (
        FIELD_EDGE_PARTITIONS,
        susceptibility_field,
        undistorted,
    )

    volume = np.random.default_rng(1).random((4, 6, 8))

    field = susceptibility_field(volume, volume, (5.0, 2.0, 3.0))
    corrected = undistorted(volume, field, (5.0, 2.0, 3.0))

    # (partition, phase, readout) goes in as (phase, readout, partition), with
    # the end partitions repeated, and the field comes back in the volume's
    # axes: partition k displaced by k plus the repeated partitions before it.
    padded = 4 + 2 * FIELD_EDGE_PARTITIONS
    assert correction.calls == [((6, 8, padded), (2.0, 3.0, 5.0), 0)]
    assert field.shape == (4, 7, 8)
    for k in range(4):
        shift = k + FIELD_EDGE_PARTITIONS
        np.testing.assert_allclose(corrected[k], np.roll(volume[k], -shift, axis=0))


def test_a_volume_field_is_fitted_at_the_slab_smoothness_and_a_slice_at_the_slice_smoothness(
    correction,
):
    from pulserver.recon.handlers.epi2d import (
        SLAB_FIELD_SMOOTHNESS,
        SLICE_FIELD_SMOOTHNESS,
        susceptibility_field,
    )

    susceptibility_field(np.ones((4, 6, 8)), np.ones((4, 6, 8)), (5.0, 2.0, 3.0))
    susceptibility_field(np.ones((6, 8)), np.ones((6, 8)), (2.0, 3.0))

    assert correction.smoothness == [SLAB_FIELD_SMOOTHNESS, SLICE_FIELD_SMOOTHNESS]


def _oversampled_header(columns, oversampling):
    """A header of one Cartesian space whose readout is sampled ``oversampling`` times over its reconstruction."""

    def fov(x):
        return SimpleNamespace(x=x, y=1e3 * FOV, z=5.0)

    space = SimpleNamespace(
        encodedSpace=SimpleNamespace(
            matrixSize=SimpleNamespace(x=round(oversampling * columns), y=4, z=1),
            fieldOfView_mm=fov(oversampling * 1e3 * FOV),
        ),
        reconSpace=SimpleNamespace(
            matrixSize=SimpleNamespace(x=columns, y=4, z=1),
            fieldOfView_mm=fov(1e3 * FOV),
        ),
        encodingLimits=SimpleNamespace(
            kspace_encoding_step_1=SimpleNamespace(minimum=0, maximum=3, center=2)
        ),
        trajectory="cartesian",
    )
    return SimpleNamespace(
        encoding=[space],
        acquisitionSystemInformation=SimpleNamespace(receiverChannels=1),
    )


def test_a_navigator_space_takes_the_readout_grid_of_the_space_it_serves():
    # A field pair on its own, coarser matrix: its navigators span the pair's
    # readout, and the scan's grid would extrapolate them far past their ends.
    from pulserver.recon import ReconContext

    scan = _oversampled_header(COLUMNS, 2.0)
    pair = _oversampled_header(COLUMNS // 2, 2.0)
    navigator = _oversampled_header(1, 1.0).encoding[0]
    navigator.reconSpace.fieldOfView_mm.x = 0.0
    navigator.encodedSpace.fieldOfView_mm.x = 0.0
    scan.encoding = [scan.encoding[0], navigator, pair.encoding[0], navigator]
    gadget = RampSampling()
    gadget.startup(ReconContext.offline(scan))

    assert gadget.geometry[1] == gadget.geometry[0]
    assert gadget.geometry[3] == gadget.geometry[2] == (COLUMNS // 2, FOV)

    half = COLUMNS // 2
    positions = 0.5 * np.sin(0.5 * np.pi * np.linspace(-1, 1, 2 * half))
    x = np.arange(half) - half // 2
    image = np.exp(-((x / 3.0) ** 2))
    sampled = np.exp(-2j * np.pi * np.outer(positions, x)) @ image
    acquisition = _acquisition(traj=(positions * half / FOV)[:, None], space=3)
    matrix, _ = gadget.operator(acquisition, sampled.size)

    grid = (np.arange(half) - half // 2) / half
    expected = np.exp(-2j * np.pi * np.outer(grid, x)) @ image
    np.testing.assert_allclose(
        sampled @ matrix, expected, atol=1e-2 * np.abs(expected).max()
    )


def test_a_readout_without_a_trajectory_is_cropped_to_the_epi_readout_grid():
    # A gradient-echo calibration line, uniformly sampled twice over: it has to
    # land on the grid the ramp-sampled EPI lines are resampled onto, or the
    # coil sensitivities estimated from it serve none of them.
    from pulserver.recon import ReconContext

    gadget = RampSampling()
    gadget.startup(ReconContext.offline(_oversampled_header(COLUMNS, 2.0)))
    full = 2 * COLUMNS
    pixel = 3
    readout = np.exp(-2j * np.pi * (np.arange(full) - full // 2) * pixel / full)
    acquisition = _acquisition()
    acquisition.center_sample = full // 2
    acquisition.discard_pre = acquisition.discard_post = 0

    out = gadget(acquisition, readout[None])

    assert out.shape == (1, COLUMNS)
    assert acquisition.center_sample == COLUMNS // 2
    expected = np.exp(
        -2j * np.pi * (np.arange(COLUMNS) - COLUMNS // 2) * pixel / COLUMNS
    )
    np.testing.assert_allclose(out[0] / out[0, COLUMNS // 2], expected, atol=1e-4)


def test_without_pyhysco_the_field_raises_rather_than_passing_the_image_on(
    monkeypatch,
):
    from bartorch import tools

    from pulserver.recon.handlers.epi2d import susceptibility_field

    def missing(*args, **kwargs):
        raise ImportError("no PyHySCO")

    monkeypatch.setattr(tools.SusceptibilityCorrection, "__init__", missing)

    with pytest.raises(ImportError):
        susceptibility_field(np.ones((6, 8)), np.ones((6, 8)), (2.0, 3.0))


def _stack_recon(monkeypatch, images, *, hysco=None, context=None):
    """An Epi2dRecon whose units are ``images[(slice, set)]``, started on an offline stream, or on ``context``.

    ``hysco`` is the reason the susceptibility correction is unavailable;
    ``None`` makes it available.
    """
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi2d as epi

    context = ReconContext.offline() if context is None else context
    plugin = epi.Epi2dRecon(
        gradient_unwarp=False, intensity_correction=False, kspace_filter=False
    )
    plugin.startup(context)
    plugin.hysco = hysco

    def unit_image(context, data):
        key = (data.counters["slice"], data.counters["set"])
        return data.data, data, images[key]

    monkeypatch.setattr(plugin, "unit_image", unit_image)
    return plugin, context


def _unit(location, set_index):
    space = SimpleNamespace(recon_fov=(0.005, 0.2, 0.2), recon_matrix=(1, 6, 8))
    reference = SimpleNamespace(
        position=(0.0, 0.0, 5.0 * location), slice_dir=(0.0, 0.0, 1.0)
    )
    return SimpleNamespace(
        counters={"slice": location, "set": set_index},
        data=SimpleNamespace(
            space=space,
            reference=reference,
            mask=np.ones((1, 6, 8), dtype=bool),
            sample_time=2e-6,
        ),
    )


def _images(count, polarities=(0, 1)):
    rng = np.random.default_rng(2)
    return {
        (location, polarity): rng.random((6, 8))
        for location in range(count)
        for polarity in polarities
    }


def test_the_reversed_reference_volume_is_sent_as_no_image_and_gives_no_field(
    monkeypatch, correction
):
    plugin, context = _stack_recon(monkeypatch, _images(1))

    assert plugin.recon(context, "", _unit(0, 1)) is None
    (result,) = plugin.recon(context, "", _unit(0, 0))

    assert correction.calls == []
    assert plugin.field is None
    assert "HYSCO" not in result.attributes.get("ImageProcessingHistory", [])


def test_without_a_field_pair_each_image_is_sent_at_once_with_one_warning(
    monkeypatch, caplog
):
    import logging

    plugin, context = _stack_recon(monkeypatch, _images(1))

    with caplog.at_level(logging.DEBUG, logger="pulserver.recon"):
        first = plugin.recon(context, "", _unit(0, 0))
        second = plugin.recon(context, "", _unit(0, 0))

    assert len(first) == len(second) == 1
    skipped = [
        r
        for r in caplog.records
        if "not corrected for susceptibility" in r.getMessage()
    ]
    assert [r.levelno for r in skipped] == [logging.WARNING, logging.DEBUG]
    assert "no field pair" in skipped[0].getMessage()


def test_without_pyhysco_each_image_is_sent_at_once_uncorrected_saying_so(
    monkeypatch, caplog
):
    import logging

    images = _images(1)
    plugin, context = _stack_recon(
        monkeypatch, images, hysco="PyHySCO is not installed (stand-in)"
    )

    with caplog.at_level(logging.INFO, logger="pulserver.recon"):
        plugin.recon(context, "", _unit(0, 1))
        (result,) = plugin.recon(context, "", _unit(0, 0))

    np.testing.assert_array_equal(result.data, images[(0, 0)])
    (warning,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "PyHySCO is not installed" in warning.getMessage()


def test_the_field_pair_of_a_stack_gives_one_field_that_corrects_every_slice(
    monkeypatch, correction
):
    from pulserver.recon.handlers.epi2d import FIELD_EDGE_PARTITIONS

    images = _images(2, polarities=(0, 2, 3))
    plugin, context = _stack_recon(monkeypatch, images)
    for location in (1, 0):
        for set_index in (2, 3):
            assert plugin.recon(context, "", _unit(location, set_index)) is None

    (first,) = plugin.recon(context, "", _unit(1, 0))
    (second,) = plugin.recon(context, "", _unit(0, 0))

    # One field for the stack, the slices in the order of their positions,
    # the end slices repeated; the stand-in displaces slice k by k voxels.
    padded = 2 + 2 * FIELD_EDGE_PARTITIONS
    assert correction.calls == [((6, 8, padded), (0.2 * 1e3 / 6, 25.0, 5.0), 0)]
    for result, location in ((first, 1), (second, 0)):
        assert result.reference.position[2] == 5.0 * location
        shift = location + FIELD_EDGE_PARTITIONS
        np.testing.assert_allclose(
            result.data, np.roll(images[(location, 0)], -shift, axis=0)
        )
        assert "HYSCO" in result.attributes["ImageProcessingHistory"]


def _hybrid(data, inverse):
    transform = np.fft.ifft if inverse else np.fft.fft
    return np.fft.fftshift(transform(np.fft.ifftshift(data)))


def _reversed(line, constant, slope):
    """``line`` read reversed, carrying ``constant + slope * u`` in hybrid space."""
    u = np.linspace(-1, 1, COLUMNS)
    phased = _hybrid(_hybrid(line, True) * np.exp(1j * (constant + slope * u)), False)
    return phased[::-1][None]


def _labelled(flags, echo, location=0):
    acquisition = _acquisition(flags)
    acquisition.idx = SimpleNamespace(user=[echo, 0, 0, 0, 0, 0, 0, 0], slice=location)
    return acquisition


def test_the_reference_phase_of_each_echo_is_removed_from_the_reversed_readouts_of_that_echo():
    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    line = _sampled(grid)
    phases = {1: (0.4, 0.8), 3: (-0.2, 1.1), 5: (0.0, 0.5)}
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    reference = AcquisitionFlag.IS_PHASECORR_DATA
    for echo in range(6):
        if echo in phases:
            data, flags = (
                _reversed(line, *phases[echo]),
                reference | AcquisitionFlag.IS_REVERSE,
            )
        else:
            data, flags = line[None], reference
        assert gadget(_labelled(flags, echo), data) is None

    for echo in (1, 3):
        corrected = gadget(
            _labelled(AcquisitionFlag.IS_REVERSE, echo), _reversed(line, *phases[echo])
        )
        np.testing.assert_allclose(corrected[0], line, atol=1e-3 * np.abs(line).max())
    # The last echo has a forward neighbour on one side only: it takes echo 3's.
    corrected = gadget(
        _labelled(AcquisitionFlag.IS_REVERSE, 5), _reversed(line, *phases[3])
    )
    np.testing.assert_allclose(corrected[0], line, atol=1e-3 * np.abs(line).max())


def test_a_slice_without_its_own_reference_takes_the_latest_and_navigators_are_ignored():
    grid = (np.arange(COLUMNS) - COLUMNS // 2) / COLUMNS
    line = _sampled(grid)
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    reference = AcquisitionFlag.IS_PHASECORR_DATA
    for echo in range(4):
        reverse = echo % 2 == 1
        flags = reference | (
            AcquisitionFlag.IS_REVERSE if reverse else AcquisitionFlag(0)
        )
        data = _reversed(line, 0.4, 0.8) if reverse else line[None]
        gadget(_labelled(flags, echo, location=2), data)
    # A navigator measuring another phase does not displace the reference.
    nav = AcquisitionFlag.IS_NAVIGATION_DATA
    for flags, data in (
        (AcquisitionFlag(0), line[None]),
        (AcquisitionFlag.IS_REVERSE, _reversed(line, -1.0, 0.1)),
        (AcquisitionFlag(0), line[None]),
    ):
        assert gadget(_labelled(flags | nav, 0), data) is None

    corrected = gadget(
        _labelled(AcquisitionFlag.IS_REVERSE, 1, location=5), _reversed(line, 0.4, 0.8)
    )

    np.testing.assert_allclose(corrected[0], line, atol=1e-3 * np.abs(line).max())


def test_reversed_readouts_without_reference_or_navigator_are_flipped_with_a_warning(
    caplog,
):
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    data = (np.arange(COLUMNS) + 1j).astype(complex)[None]

    with caplog.at_level("WARNING", logger="pulserver.recon"):
        first = gadget(_labelled(AcquisitionFlag.IS_REVERSE, 1), data)
        gadget(_labelled(AcquisitionFlag.IS_REVERSE, 3), data)

    np.testing.assert_allclose(first[0], data[0, ::-1])
    assert (
        sum("neither an odd/even phase reference" in r.message for r in caplog.records)
        == 1
    )


def test_the_epi_reconstruction_takes_in_the_phase_reference():
    from pulserver.recon.handlers.epi2d import Epi2dRecon

    recon = Epi2dRecon()
    acquisition = _labelled(AcquisitionFlag.IS_PHASECORR_DATA, 0)

    assert recon._accepts(acquisition)


@pytest.mark.parametrize("delay_us", [-3.0, 4.0])
def test_the_navigator_gives_the_read_gradient_delay_and_the_ramp_resampling_applies_it(
    delay_us,
):
    dwell_us, samples = 2.0, 2 * COLUMNS + 16
    t = np.arange(samples) * dwell_us
    rise, total = 40.0, t[-1]

    def designed(time):
        # Area under a trapezoid of unit amplitude, rising over `rise` us.
        up = np.clip(time, 0, rise) ** 2 / (2 * rise)
        flat = np.clip(time - rise, 0, total - 2 * rise)
        down = np.clip(time - (total - rise), 0, rise)
        down = down - down**2 / (2 * rise)
        return up + flat + down

    span = designed(total)
    to_pixels = 1.0 / span  # cycles per pixel, -1/2 to 1/2 across the line

    def line(sign):
        nominal = sign * (designed(t) * to_pixels - 0.5)
        played = sign * (designed(t - delay_us) * to_pixels - 0.5)
        flags = AcquisitionFlag.IS_NAVIGATION_DATA
        if sign < 0:
            flags |= AcquisitionFlag.IS_REVERSE
        acquisition = SimpleNamespace(
            flags=int(flags.value),
            traj=(nominal * COLUMNS / FOV)[:, None],
            encoding_space_ref=0,
            sample_time_us=dwell_us,
        )
        return acquisition, _sampled(played)[None]

    ramp = _ramp_gadget()
    ramp.delay_s = 0.0
    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    gadget.ramp = ramp
    for sign in (1, -1, 1):
        acquisition, data = line(sign)
        assert ramp(acquisition, data) is data
        assert gadget(acquisition, data) is None

    np.testing.assert_allclose(ramp.delay_s, 1e-6 * delay_us, rtol=0.03)


def _calibration_unit(location, polarity, kspace):
    space = SimpleNamespace(recon_fov=(0.005, 0.2, 0.2), recon_matrix=(1, 6, 8))
    reference = SimpleNamespace(
        position=(0.0, 0.0, 5.0 * location), slice_dir=(0.0, 0.0, 1.0)
    )
    ref = SimpleNamespace(
        space=space,
        reference=reference,
        image_shape=(6, 8),
        kspace=kspace,
        coils=kspace.shape[0],
    )
    return SimpleNamespace(
        counters={"slice": location, "set": polarity}, ref=ref, data=None
    )


def test_a_fleet_calibration_of_both_polarities_gives_no_field(monkeypatch, correction):
    from pulserver.recon.handlers import epi2d as epi

    monkeypatch.setattr(epi, "coil_maps", lambda *args, **kwargs: None)
    monkeypatch.setattr(epi, "_zero_filled", lambda ref: ref.kspace)
    plugin, context = _stack_recon(monkeypatch, _images(1))
    rng = np.random.default_rng(3)
    plugin.calibrations = {
        polarity: [
            _calibration_unit(
                0, polarity, rng.random((2, 1, 6, 8)).astype(np.complex64)
            )
        ]
        for polarity in (0, 1)
    }

    plugin._calibrate(context)
    plugin.recon(context, "", _unit(0, 0))

    assert correction.calls == []
    assert plugin.field is None


def test_a_spin_echo_field_pair_is_sent_as_no_image_and_its_field_corrects_every_image(
    monkeypatch, correction
):
    images = _images(1, polarities=(0, 1, 2, 3))
    plugin, context = _stack_recon(monkeypatch, images)

    assert plugin.recon(context, "", _unit(0, 2)) is None
    assert plugin.recon(context, "", _unit(0, 3)) is None
    (first,) = plugin.recon(context, "", _unit(0, 0))
    plugin.recon(context, "", _unit(0, 1))
    (later,) = plugin.recon(context, "", _unit(0, 0))

    assert len(correction.calls) == 1
    np.testing.assert_allclose(correction.blip_up[0], images[(0, 2)])
    for result in (first, later):
        np.testing.assert_allclose(result.data, np.roll(images[(0, 0)], -1, axis=0))
        assert "HYSCO" in result.attributes["ImageProcessingHistory"]


def test_a_series_without_a_field_pair_takes_the_exam_field_of_a_pair_sampled_as_it_is(
    monkeypatch, correction
):
    from pulserver.recon.handlers.epi2d import FIELD_EDGE_PARTITIONS

    images = _images(2, polarities=(0, 2, 3))
    first, context = _stack_recon(monkeypatch, images)
    for location in (0, 1):
        for set_index in (2, 3):
            first.recon(context, "", _unit(location, set_index))
    first.recon(context, "", _unit(0, 0))
    later, _ = _stack_recon(monkeypatch, images, context=context)

    (result,) = later.recon(context, "", _unit(1, 0))

    assert len(correction.calls) == 1
    shift = 1 + FIELD_EDGE_PARTITIONS
    np.testing.assert_allclose(result.data, np.roll(images[(1, 0)], -shift, axis=0))


def test_a_series_sampled_otherwise_than_the_field_pair_is_left_uncorrected_saying_so(
    monkeypatch, correction, caplog
):
    import logging

    images = _images(1, polarities=(0, 2, 3))
    first, context = _stack_recon(monkeypatch, images)
    for set_index in (2, 3):
        first.recon(context, "", _unit(0, set_index))
    first.recon(context, "", _unit(0, 0))
    later, _ = _stack_recon(monkeypatch, images, context=context)
    unit = _unit(0, 0)
    unit.data.sample_time = 4e-6

    with caplog.at_level(logging.WARNING, logger="pulserver.recon"):
        (result,) = later.recon(context, "", unit)

    np.testing.assert_array_equal(result.data, images[(0, 0)])
    assert any("phase-encode sampling" in r.getMessage() for r in caplog.records)


def test_a_plane_between_those_of_a_stack_field_takes_their_linear_interpolation():
    from pulserver.recon.handlers.epi2d import PlaneField

    fields = np.stack([np.zeros((7, 8)), np.ones((7, 8)), 3 * np.ones((7, 8))])
    field = PlaneField(
        positions=np.array([0.0, 2.0, 4.0]),
        fields=fields,
        voxel=(2.0, 2.0),
        slice_dir=(0.0, 0.0, 1.0),
        train=None,
    )

    displacement, reason = field.at([0.5, 3.0, 4.8], None, (0, 0, 1), (6, 8))
    outside, why = field.at([5.5], None, (0, 0, 1), (6, 8))

    assert reason is None
    np.testing.assert_allclose(displacement[:, 0, 0], [0.25, 2.0, 3.0])
    assert outside is None and "outside" in why


def _geometry_header(**values):
    """A header stating the user parameters ``values``, as strings, as the proxy writes them."""
    return SimpleNamespace(
        encoding=(),
        userParameters=SimpleNamespace(
            userParameterLong=[],
            userParameterDouble=[],
            userParameterString=[
                SimpleNamespace(name=name, value=str(value))
                for name, value in values.items()
            ],
        ),
    )


#: A pair at half the scan's per-line time: its field displaces half as far in the scan.
DECOUPLED = {
    "FieldPairEchoTime": 0.014,
    "FieldPairEchoSpacing": 1e-3,
    "FieldPairLineStep": 1,
    "TrainEchoTime": 0.027,
    "TrainEchoSpacing": 1e-3,
    "TrainLineStep": 2,
}


def test_a_decoupled_pair_field_is_rescaled_and_resampled_onto_the_series_grid():
    from pulserver.recon.handlers.epi2d import PlaneField

    # A field linear in position (mm) on a 16 x 16 grid over 200 mm, the phase
    # encode at its 17 voxel edges, sampled on a 32 x 40 grid over 200 x 160 mm.
    def linear(edges, centres):
        return 0.4 + 0.01 * edges[:, None] - 0.02 * centres[None, :]

    def grid(n, fov):
        return (np.arange(n) - n // 2) * fov / n

    pair_edges = (np.arange(17) - 8 - 0.5) * 12.5
    pair = linear(pair_edges, grid(16, 200.0))
    field = PlaneField(
        positions=np.array([0.0]),
        fields=pair[None],
        voxel=(12.5, 12.5),
        slice_dir=(0.0, 0.0, 1.0),
        train=((16, 16), (0.2, 0.2), 4e-6, 1),
        mm_per_hz=0.2,
        fov=(200.0, 200.0),
    )

    displacement, reason = field.at(
        [0.0],
        ((32, 40), (0.2, 0.16), 2e-6, 2),
        (0, 0, 1),
        (32, 40),
        mm_per_hz=0.05,
        fov=(200.0, 160.0),
    )

    assert reason is None and displacement.shape == (1, 33, 40)
    edges = (np.arange(33) - 16 - 0.5) * 6.25
    want = 0.25 * linear(edges, grid(40, 160.0))
    # The series' last edges lie beyond the pair's, which hold their value.
    inside = edges <= pair_edges[-1]
    np.testing.assert_allclose(displacement[0][inside], want[inside], atol=1e-6)


def test_a_series_sampled_otherwise_than_a_decoupled_pair_is_unwarped_by_its_rescaled_field(
    monkeypatch, correction
):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers.epi2d import PAIR_T2STAR

    images = _images(1, polarities=(2, 3))
    rng = np.random.default_rng(3)
    images[(0, 0)] = rng.random((12, 16))
    context = ReconContext.offline(_geometry_header(**DECOUPLED))
    plugin, _ = _stack_recon(monkeypatch, images, context=context)
    for set_index in (2, 3):
        plugin.recon(context, "", _unit(0, set_index))
    scan = _unit(0, 0)
    scan.data.space = SimpleNamespace(
        recon_fov=(0.005, 0.2, 0.2), recon_matrix=(1, 12, 16)
    )
    scan.data.mask = np.ones((1, 12, 16), dtype=bool)

    (result,) = plugin.recon(context, "", scan)

    # The stand-in displaces the pair's slice by one of its 33.3 mm voxels; at
    # half the per-line time that is one of the scan's 16.7 mm voxels. The
    # field is fitted at the pair's echo time, the unwarp at the scan's.
    # (bartorch.interpolate samples in single precision)
    np.testing.assert_allclose(
        result.data, np.roll(images[(0, 0)], -1, axis=0), rtol=1e-5
    )
    assert "HYSCO" in result.attributes["ImageProcessingHistory"]
    assert correction.jacobian == [{"echo_time": 0.014, "t2star": PAIR_T2STAR}]
    assert plugin.jacobian == {"echo_time": 0.027, "t2star": PAIR_T2STAR}


def _slab_maps(context, polarity, centre_mm, partitions):
    from pulserver.recon._calibration import CoilSensitivities

    maps = np.zeros((2, partitions, 6, 8), dtype=np.complex64)
    maps[:] = (np.arange(partitions) + 10 * polarity)[None, :, None, None]
    key = (0, polarity) if polarity else 0
    context.coil_maps[key] = CoilSensitivities(
        maps=maps,
        coils=("0", "1"),
        noise=None,
        basis=None,
        geometry={
            "position": (0.0, 0.0, centre_mm),
            "slice_dir": (0.0, 0.0, 1.0),
            "extent": (2.0 * partitions, 200.0, 200.0),
        },
        method="stand-in",
        source=None,
    )


def _plane(position_mm, set_index):
    unit = _unit(0, set_index)
    unit.data.reference.position = (0.0, 0.0, position_mm)
    unit.data.image_shape = (6, 8)
    return unit


def test_a_plane_on_a_slab_partition_takes_that_partitions_maps_of_its_polarity():
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers.epi3d import FIELD_PAIR_SETS, slab_plane_maps

    context = ReconContext.offline()
    for polarity in (0, 1):
        _slab_maps(context, polarity, centre_mm=10.0, partitions=4)
    forward, reversed_ = FIELD_PAIR_SETS

    # Partition p of 4 lies at 10 + (p - 2) * 2 mm.
    assert slab_plane_maps(context, _plane(8.0, forward))[0, 0, 0, 0] == 1
    assert slab_plane_maps(context, _plane(12.0, reversed_))[0, 0, 0, 0] == 13
    assert slab_plane_maps(context, _plane(9.0, forward)) is None
    assert slab_plane_maps(context, _plane(20.0, forward)) is None


def test_field_pair_planes_read_before_the_slab_calibration_wait_for_its_maps(
    monkeypatch, correction
):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi3d as epi

    context = ReconContext.offline()
    plugin = epi.Epi3dRecon(
        gradient_unwarp=False, intensity_correction=False, kspace_filter=False
    )
    plugin.startup(context)
    plugin.hysco = None
    images = _images(1, polarities=(0, 2, 3))
    unfolded = []

    def image(kspace, shape, context_, data):
        key = (data.counters["slice"], data.counters["set"])
        if key[1] == 0:
            _slab_maps(context, 0, centre_mm=0.0, partitions=4)
        else:
            unfolded.append(int(epi.slab_plane_maps(context, data)[0, 0, 0, 0]))
        return images[key]

    monkeypatch.setattr(plugin, "image", image)
    monkeypatch.setattr(epi, "averaged", lambda buffer: buffer.kspace)
    monkeypatch.setattr(epi, "coil_maps", lambda *args, **kwargs: None)

    def unit(set_index):
        data = _plane(0.0, set_index)
        data.ref = None
        data.data.kspace = np.zeros((2, 6, 8), dtype=np.complex64)
        return data

    assert plugin.recon(context, "", unit(2)) is None
    assert plugin.recon(context, "", unit(3)) is None
    assert unfolded == []
    (result,) = plugin.recon(context, "", unit(0))

    assert unfolded == [2, 2]
    assert len(correction.calls) == 1
    assert "HYSCO" in result.attributes["ImageProcessingHistory"]


@pytest.mark.parametrize("unit_set", [3])
def test_a_reversed_volume_of_a_slab_is_unfolded_by_the_slab_calibrations_reversed_maps(
    unit_set,
):
    data = ReconData("", counters={"slice": 0, "set": unit_set})
    volume = np.zeros((2, 4, 8, 8), np.complex64)

    assert _polarity_of(data, volume).counters["set"] == 1
    assert data.counters["set"] == unit_set


def test_a_forward_or_single_plane_unit_keeps_its_own_set_for_its_maps():
    forward = ReconData("", counters={"slice": 0, "set": 2})
    plane = ReconData("", counters={"slice": 0, "set": 3})

    assert _polarity_of(forward, np.zeros((2, 4, 8, 8))) is forward
    assert _polarity_of(plane, np.zeros((2, 1, 8, 8))) is plane


@pytest.mark.parametrize(
    ("acceleration", "expected"),
    [(1.0, 6), (4.0, 6), (5.9, 6), (6.0, 12), (8.0, 12)],
)
def test_twelve_virtual_channels_serve_a_solve_of_six_fold_acceleration_or_more(
    acceleration, expected
):
    from pulserver.recon.handlers.epi2d import virtual_coils_for

    assert virtual_coils_for(6, acceleration) == expected


def test_a_stream_of_a_highly_accelerated_header_compresses_to_twelve_channels_first():
    from pulserver.mrd._metadata import ACCELERATION_PER_SOLVE
    from pulserver.recon.gadgets import CompressChannels
    from pulserver.recon.handlers.epi2d import Epi2dRecon

    header = SimpleNamespace(
        userParameters=SimpleNamespace(
            userParameterLong=[],
            userParameterDouble=[],
            userParameterString=[
                SimpleNamespace(name=ACCELERATION_PER_SOLVE, value="6")
            ],
        )
    )
    recon = Epi2dRecon()
    recon.startup(SimpleNamespace(header=header, exam={}))

    assert recon.gadgets[1] is recon.gadget(CompressChannels)
    assert recon.gadget(CompressChannels).n_virtual == recon.virtual_coils == 12


def test_epi_compresses_first_with_a_geometric_basis_and_leaves_its_readouts_on_the_ramp_resampling_grid():
    from pulserver.recon.gadgets import CompressChannels, Prewhiten
    from pulserver.recon.handlers.epi2d import Epi2dRecon, RampSampling

    recon = Epi2dRecon()
    recon.startup(SimpleNamespace(header=SimpleNamespace(), exam={}))
    compress = recon.gadget(CompressChannels)

    assert isinstance(recon.gadgets[0], Prewhiten) and recon.gadgets[1] is compress
    assert compress.geometric
    assert compress.grid == recon.gadget(RampSampling).compression_grid


def test_each_readout_of_an_excitation_is_corrected_as_bartorch_corrects_it():
    import torch
    from bartorch import tools

    gadget = EpiPhaseCorrection()
    gadget.startup(SimpleNamespace(header=None))
    gadget.slabs = {0}
    _excitation(gadget, 0.0, 0.0)
    _excitation(gadget, 0.4, 0.2)
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, 3, COLUMNS)) + 1j * rng.standard_normal(
        (4, 3, COLUMNS)
    )
    data = data.astype(np.complex64)

    for line in data:
        want = tools.EpiPhaseCorrection.from_coefficients(gadget.excitation)(
            torch.from_numpy(line), reversed=True
        )
        got = gadget(_acquisition(AcquisitionFlag.IS_REVERSE), line)
        np.testing.assert_allclose(got, want.numpy(), atol=1e-5 * np.abs(line).max())


def test_the_pair_echo_time_and_t2star_weight_the_field_and_the_unwarp_alike(
    monkeypatch,
):
    import torch
    from bartorch import tools

    from pulserver.recon.handlers.epi2d import (
        PAIR_T2STAR,
        _pair_echo_time,
        jacobian_options,
        susceptibility_field,
        undistorted,
    )

    seen = []

    def fit(up, down, **options):
        seen.append(
            (
                "fit",
                {k: options.get(k) for k in ("jacobian_weight", "echo_time", "t2star")},
            )
        )
        return SimpleNamespace(
            field_map=torch.zeros(up.shape[0] + 1, *up.shape[1:], dtype=up.dtype)
        )

    def unwarp(image, field, **options):
        seen.append(
            (
                "unwarp",
                {k: options.get(k) for k in ("jacobian_weight", "echo_time", "t2star")},
            )
        )
        return image

    def initialize(self, *args, **kwargs):
        self.field_map = fit(*args, **kwargs).field_map

    def restore(cls, field, **options):
        return SimpleNamespace(apply=lambda image: unwarp(image, field, **options))

    monkeypatch.setattr(tools.SusceptibilityCorrection, "__init__", initialize)
    monkeypatch.setattr(
        tools.SusceptibilityCorrection, "from_displacement", classmethod(restore)
    )
    header = _timed_header(0.022, 0.005)
    options = jacobian_options(None, PAIR_T2STAR, _pair_echo_time(header))
    image = np.ones((6, 8))
    field = susceptibility_field(image, image, (2.0, 3.0), **options)
    undistorted(image, field, (2.0, 3.0), **options)

    weighted = {"jacobian_weight": None, "echo_time": 0.022, "t2star": PAIR_T2STAR}
    assert seen == [("fit", weighted), ("unwarp", weighted)]


def test_the_jacobian_options_fall_back_to_the_full_jacobian_without_an_echo_time_or_t2star():
    from pulserver.recon.handlers.epi2d import (
        PAIR_T2STAR,
        _pair_echo_time,
        jacobian_options,
    )

    no_times = SimpleNamespace(
        encoding=(),
        userParameters=SimpleNamespace(
            userParameterLong=[], userParameterDouble=[], userParameterString=[]
        ),
    )
    assert _pair_echo_time(no_times) is None
    assert jacobian_options(None, PAIR_T2STAR, None) == {}
    assert jacobian_options(None, None, 0.022) == {}
    assert jacobian_options(0.4, PAIR_T2STAR, 0.022) == {"jacobian_weight": 0.4}
    with_te = SimpleNamespace(
        **vars(no_times), sequenceParameters=SimpleNamespace(TE=[25.0])
    )
    assert _pair_echo_time(with_te) == pytest.approx(0.025)


def test_epirecon_weights_the_jacobian_by_default_and_checks_its_options():
    from pulserver.recon.handlers.epi2d import PAIR_T2STAR, Epi2dRecon

    assert Epi2dRecon().t2star == PAIR_T2STAR
    assert Epi2dRecon(t2star=None).t2star is None
    with pytest.raises(ValueError, match="in \\(0, 1\\]"):
        Epi2dRecon(jacobian_weight=1.5)
    with pytest.raises(ValueError, match="positive"):
        Epi2dRecon(t2star=0.0)


def test_a_stream_of_calibrations_alone_is_calibrated_when_it_ends():
    from pulserver.recon.handlers.epi2d import Epi2dRecon

    recon = Epi2dRecon.__new__(Epi2dRecon)
    recon.calibrations = {0: ["body-coil calibration"]}
    calibrated = []
    recon._calibrate = lambda context: calibrated.append(recon.calibrations)
    recon.finish(context=None)
    assert calibrated == [{0: ["body-coil calibration"]}]


VOLUMES, PARTITIONS, LINES, SAMPLES, COILS = 3, 3, 4, 8, 2


def _slab_header():
    """One 3D encoding space of ``VOLUMES`` repetitions."""
    matrix = SimpleNamespace(
        matrixSize=SimpleNamespace(x=SAMPLES, y=LINES, z=PARTITIONS),
        fieldOfView_mm=None,
    )

    def limit(extent):
        return SimpleNamespace(minimum=0, maximum=extent - 1, center=extent // 2)

    space = SimpleNamespace(
        encodedSpace=matrix,
        reconSpace=matrix,
        encodingLimits=SimpleNamespace(
            repetition=limit(VOLUMES),
            kspace_encoding_step_1=limit(LINES),
            kspace_encoding_step_2=limit(PARTITIONS),
        ),
        trajectory="cartesian",
    )
    return SimpleNamespace(
        encoding=[space],
        acquisitionSystemInformation=SimpleNamespace(receiverChannels=COILS),
    )


def _slab_volumes():
    """The readouts of ``VOLUMES`` repetitions of a 3D slab, each partition a navigator then its lines, flagged as the proxy flags a chain file that writes no slice counter."""
    import ismrmrd

    from pulserver.proxy._enrich import _mark_boundaries

    rows = [
        (volume, partition, line)
        for volume in range(VOLUMES)
        for partition in range(PARTITIONS)
        for line in range(-1, LINES)
    ]
    counters = {
        "REP": np.array([volume for volume, _, _ in rows], np.int32),
        "PAR": np.array([partition for _, partition, _ in rows], np.int32),
        "LIN": np.array([max(line, 0) for _, _, line in rows], np.int32),
    }
    navigator = np.array([line < 0 for _, _, line in rows])
    flags = np.where(
        navigator,
        np.uint64(AcquisitionFlag.IS_NAVIGATION_DATA.value),
        np.uint64(0),
    )
    _mark_boundaries(flags, counters, navigator.astype(np.int32), set(counters))
    rng = np.random.default_rng(0)
    readouts = []
    for (volume, partition, line), flag in zip(rows, flags, strict=True):
        acquisition = ismrmrd.Acquisition()
        acquisition.resize(SAMPLES, COILS)
        acquisition.data[:] = rng.standard_normal((COILS, SAMPLES))
        acquisition.center_sample = SAMPLES // 2
        acquisition.flags = int(flag)
        acquisition.idx.repetition = volume
        acquisition.idx.kspace_encode_step_2 = partition
        acquisition.idx.kspace_encode_step_1 = max(line, 0)
        readouts.append(acquisition)
    return readouts


def _slab_stream(worker, triggers=None):
    """Return the units left open when the slab's readouts end, the outputs ``receive`` and ``flush`` emit as ``(repetition, value)``, and the threads ``recon`` ran in.

    Each volume's output is its k-space sum plus half the previous output, so
    a unit's output depends on the units reconstructed before it.
    """
    import threading

    from pulserver.recon import ReconContext, ReconPlugin
    from pulserver.recon.handlers.epi2d import Epi2dRecon

    model = Epi2dRecon()

    class Volumes(ReconPlugin):
        def __init__(self):
            super().__init__(
                triggers=model.triggers if triggers is None else triggers,
                axes=model.axes,
                merge=model.merge,
                reject_flags=AcquisitionFlag.IS_NAVIGATION_DATA,
            )
            self.recon_in_worker = worker

        def startup(self, context):
            super().startup(context)
            self.previous = 0.0
            self.threads = set()

        def recon(self, context, branch, data):
            self.threads.add(threading.current_thread() is threading.main_thread())
            self.previous = float(np.abs(data.data.kspace).sum()) + 0.5 * self.previous
            return np.full((2, 2), self.previous, dtype=np.float32)

    plugin = Volumes().spawn()
    context = ReconContext.offline(_slab_header())
    plugin.startup(context)
    received = []
    for readout in _slab_volumes():
        received += plugin.receive(readout, context)
    still_open = len(plugin._units)
    flushed = plugin.flush(context)

    def outputs(emitted):
        return [
            (int(data.counters["repetition"]), float(output[0, 0]))
            for data, output in emitted
        ]

    return still_open, outputs(received), outputs(flushed), plugin.threads


def test_slab_volumes_without_a_slice_counter_close_at_their_last_readouts_in_a_worker_or_not():
    open_inline, received, flushed, inline = _slab_stream(worker=False)
    open_threaded, *threaded, worker = _slab_stream(worker=True)

    assert open_inline == open_threaded == 0
    assert flushed == []
    assert [repetition for repetition, _ in received] == list(range(VOLUMES))
    assert threaded[0] + threaded[1] == received
    assert inline == {True}
    assert worker == {False}


def test_slab_volumes_closed_at_their_last_readouts_give_what_they_give_closed_at_the_end():
    still_open, received, at_the_end, _ = _slab_stream(
        worker=False, triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE}
    )
    _, at_their_last_readouts, _, _ = _slab_stream(worker=False)

    assert still_open == VOLUMES
    assert received == []
    assert at_their_last_readouts == at_the_end


@pytest.mark.parametrize("spin_echo", [1, 0])
def test_a_spin_echo_field_pair_is_fitted_with_the_full_jacobian(spin_echo):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi2d as epi

    header = _geometry_header(**DECOUPLED, FieldPairSpinEcho=spin_echo)
    plugin = epi.Epi2dRecon(gradient_unwarp=False, intensity_correction=False)
    plugin.startup(ReconContext.offline(header))

    assert plugin.pair_geometry.spin_echo is bool(spin_echo)
    assert (plugin.pair_jacobian == {}) is bool(spin_echo)
    assert plugin.jacobian.get("echo_time") == 0.027


@pytest.mark.parametrize(
    "header",
    [
        None,
        _timed_header(
            0.025, 0.005, FieldPairEchoTime="late", FieldPairNavigatorEchoTime=0.004
        ),
        _timed_header(0.025, 0.005, FieldPairEchoTime=0.02),
    ],
    ids=["no header", "unreadable", "no navigator time"],
)
def test_a_field_pair_without_a_readable_navigator_time_keeps_its_excitation_phase(
    header,
):
    assert _pair_navigator_scale(header) is None


def test_a_field_pair_plane_at_a_coarser_matrix_lands_on_the_unit_plane_with_its_image(
    device,
):
    import torch

    def smooth(n_y, n_x):
        # one in-band Fourier component over the same field of view
        yy, xx = np.meshgrid(
            (np.arange(n_y) - n_y // 2) / n_y,
            (np.arange(n_x) - n_x // 2) / n_x,
            indexing="ij",
        )
        return torch.tensor(
            np.exp(2j * np.pi * (3 * yy - 2 * xx)), dtype=torch.complex64, device=device
        )

    coarse, fine = smooth(16, 12), smooth(64, 48)
    landed = _on_plane(coarse[None], (64, 48))
    assert tuple(landed.shape) == (64, 48)
    scale = (landed * fine.conj()).sum() / (fine.abs() ** 2).sum()
    assert torch.allclose(landed, scale * fine, atol=1e-4 * float(landed.abs().max()))
    assert torch.equal(_on_plane(fine, (64, 48)), fine)
