"""Compression of a unit's channels to virtual channels, against eigenvalues and images computed here."""

from __future__ import annotations

import ismrmrd
import numpy as np
import pytest
from conftest import (
    acs_readouts,
    calibration_header,
    centred_kspace,
    coil_phantom,
    combine,
    play,
    readouts,
    relative_difference,
    stream_plugin,
)

from pulserver import recon
from pulserver.recon._calibration import CoilSensitivities, _geometry
from pulserver.recon.plugin import COIL_SENSITIVITIES

pytest.importorskip("bartorch")

COILS = 6
MATRIX = 32
ACS = 16

#: Compression to the rank of the coil data discards nothing, so the two
#: reconstructions differ by single-precision round-off.
ROUND_OFF = 1e-5

#: What the maps estimated from the data differ from the sensitivities by.
ESTIMATION = 2e-2


def estimate():
    from bartorch import apps

    return apps.nlinv_maps


def image_of(n_virtual=None):
    """A step that images a unit with maps from its calibration data, compressing it first where asked."""

    def step(context, data):
        if n_virtual is not None:
            data = recon.CoilCompression(n_virtual)(context, data)
        maps = recon.coil_maps(context, data, estimate=estimate()).cpu().numpy()
        return combine(data.data.kspace, maps)

    return step


def channel_covariance(kspace):
    flat = kspace.reshape(kspace.shape[0], -1)
    return flat @ flat.conj().T


def test_virtual_channels_are_uncorrelated_and_carry_the_leading_eigenvalues(device):
    """The compressed calibration k-space has the channel covariance diag(λ₁..λₙ) of the n leading eigenvalues of the original's."""
    _, _, kspace = coil_phantom(COILS, MATRIX)
    plugin = stream_plugin(
        lambda context, data: recon.CoilCompression(3)(context, data)
    )

    play(
        plugin,
        calibration_header(COILS, MATRIX),
        acs_readouts(kspace, acs=ACS),
        device=device,
    )

    (unit,) = plugin.results
    centre = slice(MATRIX // 2 - ACS // 2, MATRIX // 2 + ACS // 2)
    eigenvalues = np.linalg.eigvalsh(channel_covariance(kspace[:, centre]))[::-1]
    covariance = channel_covariance(unit.ref.kspace)
    np.testing.assert_allclose(np.diag(covariance).real, eigenvalues[:3], rtol=1e-4)
    off_diagonal = covariance - np.diag(np.diag(covariance))
    assert np.abs(off_diagonal).max() < 1e-5 * eigenvalues[0]


def test_a_unit_without_calibration_readouts_gives_its_basis_from_its_imaging_k_space(
    device,
):
    _, _, kspace = coil_phantom(COILS, MATRIX)
    plugin = stream_plugin(
        lambda context, data: recon.CoilCompression(3)(context, data)
    )

    play(
        plugin,
        calibration_header(COILS, MATRIX),
        readouts(kspace, last=("ACQ_LAST_IN_SLICE",)),
        device=device,
    )

    (unit,) = plugin.results
    eigenvalues = np.linalg.eigvalsh(channel_covariance(kspace))[::-1]
    covariance = channel_covariance(unit.data.kspace)
    np.testing.assert_allclose(np.diag(covariance).real, eigenvalues[:3], rtol=1e-4)
    assert unit.ref is None


def test_compression_leaves_the_unit_it_is_given_as_it_was(device):
    _, _, kspace = coil_phantom(COILS, MATRIX)
    compressed = []

    def step(context, data):
        before = data.data.kspace.copy()
        compressed.append(recon.CoilCompression(3)(context, data))
        np.testing.assert_array_equal(data.data.kspace, before)
        return data

    plugin = stream_plugin(step)
    play(
        plugin,
        calibration_header(COILS, MATRIX),
        acs_readouts(kspace),
        device=device,
    )

    (original,) = plugin.results
    (virtual,) = compressed
    assert original.data.kspace.shape[0] == COILS
    assert virtual.data.kspace.shape == (3, MATRIX, MATRIX)
    assert virtual.data.coils == 3
    assert virtual.counters is original.counters
    assert virtual.acquisitions is original.acquisitions


def _two_slices(by_slice, ids, first, second, *, device="cpu"):
    """Compress a unit of slice 0, one of slice 1 and slice 0 again; return the compressed units."""

    def step(context, data):
        compressed = recon.CoilCompression(3, by_slice=by_slice)(context, data)
        ids.append(context.coil_compression.id)
        return compressed

    plugin = stream_plugin(step)
    play(
        plugin,
        calibration_header(COILS, MATRIX, slices=2),
        acs_readouts(first, slice_index=0)
        + acs_readouts(second, slice_index=1)
        + acs_readouts(first, slice_index=0),
        device=device,
    )
    return plugin.results


def _on_channels(channels):
    """Calibration k-space of the phantom received by ``channels`` only."""
    _, _, kspace = coil_phantom(COILS, MATRIX)
    kept = np.zeros_like(kspace)
    kept[list(channels)] = kspace[list(channels)]
    return kept


def test_each_slice_location_keeps_a_basis_of_its_own(device):
    ids = []

    _two_slices(
        True, ids, _on_channels(range(3)), _on_channels([0, 4, 5]), device=device
    )

    assert ids[0] != ids[1]
    assert ids[2] == ids[0]


def test_a_slice_seen_by_channels_the_first_slice_does_not_see_keeps_its_signal(
    device,
):
    first, second = _on_channels(range(3)), _on_channels(range(3, COILS))

    _, kept, _ = _two_slices(True, [], first, second, device=device)

    np.testing.assert_allclose(
        np.linalg.norm(kept.data.kspace), np.linalg.norm(second), rtol=ROUND_OFF
    )


def test_one_basis_for_the_stream_is_that_of_the_first_unit(device):
    """A later unit whose channels lie in the span of the basis keeps its norm."""
    image, maps, kspace = coil_phantom(COILS, MATRIX)
    later = centred_kspace(maps * np.roll(image, 5, axis=0))
    ids = []

    _, second, _ = _two_slices(False, ids, kspace, later, device=device)

    assert ids[0] == ids[1] == ids[2]
    assert second.data.kspace.shape[0] == 3
    np.testing.assert_allclose(
        np.linalg.norm(second.data.kspace), np.linalg.norm(later), rtol=ROUND_OFF
    )


@pytest.mark.parametrize("n_virtual", [3, 4])
def test_compressed_data_and_maps_reconstruct_the_uncompressed_image(device, n_virtual):
    """SENSE over the virtual channels, with maps estimated from the compressed calibration data, gives the image of all the channels."""
    image, maps, kspace = coil_phantom(COILS, MATRIX)
    header = calibration_header(COILS, MATRIX)
    acquisitions = acs_readouts(kspace, acs=ACS)
    plain = stream_plugin(image_of())
    virtual = stream_plugin(image_of(n_virtual))

    play(plain, header, acquisitions, device=device)
    play(virtual, header, acquisitions, device=device)

    (full,), (compressed,) = plain.results, virtual.results
    sensitivity = np.sqrt((np.abs(maps) ** 2).sum(axis=0))
    truth = np.abs(image) * sensitivity
    assert relative_difference(np.abs(compressed), np.abs(full)) < ROUND_OFF
    assert relative_difference(np.abs(full), truth) < ESTIMATION
    assert relative_difference(np.abs(compressed), truth) < ESTIMATION


def test_maps_estimated_from_compressed_data_are_recorded_with_the_basis(device):
    _, _, kspace = coil_phantom(COILS, MATRIX)
    plugin = stream_plugin(image_of(3))

    context = play(
        plugin,
        calibration_header(COILS, MATRIX),
        acs_readouts(kspace),
        device=device,
    )

    stored = context.coil_maps[0]
    assert stored.basis == context.coil_compression.id
    assert stored.maps.shape == (3, MATRIX, MATRIX)
    assert stored.coils == tuple(f"H{index}" for index in range(COILS))


def publish_maps(n_virtual):
    """A calibration series' step: image with the maps, then leave them to the exam."""

    def step(context, data):
        image_of(n_virtual)(context, data)
        context.coil_sensitivities = context.coil_maps[0]

    return step


def request_maps(n_virtual):
    """A later series' step: ask for the maps of an unit that has no calibration readouts."""

    def step(context, data):
        if n_virtual is not None:
            data = recon.CoilCompression(n_virtual)(context, data)
        return recon.coil_maps(context, data, estimate=estimate())

    return step


def test_exam_maps_of_a_compressed_series_are_refused_by_an_uncompressed_one(
    tmp_path, device
):
    measured, asked = 3, None
    reason = r"basis differs: stored '\w+', this unit None"
    _, _, kspace = coil_phantom(COILS, MATRIX)
    header = calibration_header(COILS, MATRIX)
    play(
        stream_plugin(publish_maps(measured)),
        header,
        acs_readouts(kspace),
        exam=recon.ExamCache("exam-1", tmp_path),
        device=device,
    )
    imaging = stream_plugin(request_maps(asked))

    with pytest.raises(recon.MissingCalibration, match=reason):
        play(
            imaging,
            header,
            readouts(kspace, last=("ACQ_LAST_IN_SLICE",)),
            exam=recon.ExamCache("exam-1", tmp_path),
            device=device,
        )


def test_more_virtual_channels_than_the_unit_has_are_refused(device):
    _, _, kspace = coil_phantom(COILS, MATRIX)

    with pytest.raises(ValueError, match="cannot keep 7 virtual channels of 6"):
        play(
            stream_plugin(
                lambda context, data: recon.CoilCompression(7)(context, data)
            ),
            calibration_header(COILS, MATRIX),
            acs_readouts(kspace),
            device=device,
        )


def test_a_stream_keeps_one_basis(device):
    _, _, kspace = coil_phantom(COILS, MATRIX)

    def step(context, data):
        recon.CoilCompression(3)(context, data)
        recon.CoilCompression(4)(context, data)

    with pytest.raises(ValueError, match="keeps 3 virtual channels, not the 4"):
        play(
            stream_plugin(step),
            calibration_header(COILS, MATRIX),
            acs_readouts(kspace),
            device=device,
        )


@pytest.mark.parametrize("n_virtual", [0, -1])
def test_fewer_than_one_virtual_channel_is_refused(n_virtual):
    with pytest.raises(ValueError, match="at least 1"):
        recon.CoilCompression(n_virtual)


def test_uncompressed_exam_maps_are_projected_onto_the_basis_a_later_series_compresses_by(
    tmp_path, device
):
    """Projected maps times the object are the compressed coil images, as SENSE needs."""
    image, maps, kspace = coil_phantom(COILS, MATRIX)
    header = calibration_header(COILS, MATRIX)
    exam = recon.ExamCache("exam-1", tmp_path)
    exam[COIL_SENSITIVITIES] = CoilSensitivities(
        maps=maps,
        coils=tuple(f"H{index}" for index in range(COILS)),
        noise=None,
        basis=None,
        geometry=_geometry(header, capture_ref(header, kspace)),
        method="phantom",
        source="7",
    )

    def step(context, data):
        data = recon.CoilCompression(3)(context, data)
        return data, recon.coil_maps(context, data, estimate=estimate())

    plugin = stream_plugin(step)
    play(
        plugin,
        header,
        readouts(kspace, last=("ACQ_LAST_IN_SLICE",)),
        exam=exam,
        device=device,
    )
    ((data, projected),) = plugin.results

    coil_images = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(data.data.kspace, axes=(-2, -1)), norm="ortho"),
        axes=(-2, -1),
    )
    assert projected.shape == (3, MATRIX, MATRIX)
    assert relative_difference(projected.numpy() * image, coil_images) < 1e-4


def capture_ref(header, kspace):
    """The imaging k-space buffer a stream of ``kspace`` closes, for its geometry."""
    plugin = stream_plugin()
    play(plugin, header, readouts(kspace, last=("ACQ_LAST_IN_SLICE",)))
    (data,) = plugin.results
    return data.data


def streaming_context(coils=8, trajectory="cartesian"):
    return recon.ReconContext(
        header=calibration_header(coils, MATRIX, trajectory=trajectory),
        exam=recon.ExamCache("exam"),
    )


def started(gadget, context):
    gadget.startup(context)
    return gadget


def led_by_calibration(kspace, acs=ACS):
    """The readouts of ``kspace``, its central ``acs`` lines first and flagged calibration and imaging; the slice closes with the last."""
    lines = kspace.shape[1]
    centre = range(lines // 2 - acs // 2, lines // 2 + acs // 2)
    outside = [line for line in range(lines) if line not in centre]
    return readouts(
        kspace, "ACQ_IS_PARALLEL_CALIBRATION_AND_IMAGING", lines=centre
    ) + readouts(kspace, lines=outside, last=("ACQ_LAST_IN_SLICE",))


def test_calibration_readouts_are_held_then_given_on_projected_ahead_of_the_first_imaging_readout():
    _, _, kspace = coil_phantom(8, MATRIX)
    context = streaming_context()
    gadget = started(recon.CompressChannels(4), context)
    acquisitions = led_by_calibration(kspace)

    held = [gadget(a, np.asarray(a.data)) for a in acquisitions[:ACS]]
    given = gadget(acquisitions[ACS], np.asarray(acquisitions[ACS].data))

    assert held == [None] * ACS
    assert [acquisition for acquisition, _ in given] == acquisitions[: ACS + 1]
    basis = context.coil_compression
    virtual = basis.matrix[:4].conj()
    for acquisition, readout in given:
        np.testing.assert_allclose(
            readout, virtual @ np.asarray(acquisition.data), rtol=1e-5, atol=1e-6
        )
    later = acquisitions[ACS + 1]
    assert gadget(later, np.asarray(later.data)).shape == (4, MATRIX)


def test_the_basis_comes_from_the_calibration_readouts_of_the_first_contrast():
    """The first contrast's samples, projected, carry its three leading eigenvalues; noise of a later contrast takes no part."""
    _, _, kspace = coil_phantom(8, MATRIX)
    context = streaming_context()
    gadget = started(recon.CompressChannels(3), context)
    first = readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(8, 24))
    noise = np.random.default_rng(0).standard_normal(kspace.shape)
    later = readouts(
        100 * noise.astype(np.complex64),
        "ACQ_IS_PARALLEL_CALIBRATION",
        lines=range(8, 24),
    )
    for acquisition in later:
        acquisition.idx.contrast = 1
    for acquisition in [*first, *later]:
        gadget(acquisition, np.asarray(acquisition.data))
    gadget.release()

    samples = np.concatenate([np.asarray(a.data) for a in first], axis=1)
    eigenvalues = np.sort(np.linalg.eigvalsh(samples @ samples.conj().T))[::-1][:3]
    virtual = context.coil_compression.matrix[:3].conj() @ samples
    np.testing.assert_allclose(
        np.real(np.diag(virtual @ virtual.conj().T)), eigenvalues, rtol=1e-3
    )


def test_a_stream_led_by_imaging_readouts_is_held_to_its_kspace_centre_and_gives_the_basis():
    _, _, kspace = coil_phantom(8, MATRIX)
    context = streaming_context()
    gadget = started(recon.CompressChannels(4), context)
    lines = readouts(kspace, lines=range(MATRIX))

    given = [gadget(a, np.asarray(a.data)) for a in lines]

    centre = MATRIX // 2
    assert all(out is None for out in given[:centre])
    assert [acquisition for acquisition, _ in given[centre]] == lines[: centre + 1]
    assert all(data.shape == (4, MATRIX) for _, data in given[centre])
    assert all(out.shape == (4, MATRIX) for out in given[centre + 1 :])
    assert context.coil_compression.n_virtual == 4


def test_a_stack_whose_slices_each_carry_calibration_gives_one_basis_from_every_slice():
    """Two slices seen by disjoint channels: a basis from the first slice alone would keep nothing of the second."""
    _, _, kspace = coil_phantom(8, MATRIX)
    first, second = np.zeros_like(kspace), np.zeros_like(kspace)
    first[:2], second[2:4] = kspace[:2], kspace[2:4]
    context = recon.ReconContext(
        header=calibration_header(8, MATRIX, slices=2), exam=recon.ExamCache("exam")
    )
    gadget = started(recon.CompressChannels(4), context)
    stack = led_by_calibration(first)
    later = led_by_calibration(second)
    for acquisition in later:
        acquisition.idx.slice = 1

    held = [gadget(a, np.asarray(a.data)) for a in [*stack, *later[:ACS]]]
    given = gadget(later[ACS], np.asarray(later[ACS].data))

    assert held == [None] * (len(stack) + ACS)
    assert [acquisition for acquisition, _ in given] == [*stack, *later[: ACS + 1]]
    samples = np.concatenate([np.asarray(a.data) for a in later[:ACS]], axis=1)
    kept = context.coil_compression.matrix[:4].conj() @ samples
    np.testing.assert_allclose(np.linalg.norm(kept), np.linalg.norm(samples), rtol=1e-4)


def test_a_readout_held_for_a_missing_slices_calibration_costs_the_same_however_many_are_held(
    monkeypatch,
):
    _, _, kspace = coil_phantom(8, MATRIX)
    context = recon.ReconContext(
        header=calibration_header(8, MATRIX, slices=2), exam=recon.ExamCache("exam")
    )
    gadget = started(recon.CompressChannels(4), context)
    stream = led_by_calibration(kspace)
    checks = []
    original = recon.gadgets.carries
    monkeypatch.setattr(
        recon.gadgets, "carries", lambda *args: checks.append(1) or original(*args)
    )

    for acquisition in stream:
        assert gadget(acquisition, np.asarray(acquisition.data)) is None

    assert len(checks) <= 4 * len(stream)


def test_a_calibration_space_of_one_slice_gives_the_basis_at_the_first_imaging_readout_of_a_slab_of_many():
    _, _, kspace = coil_phantom(8, MATRIX)
    header = calibration_header(8, MATRIX, slices=4, calibration=MATRIX)
    header.encoding[1].encodingLimits.slice = None
    context = recon.ReconContext(header=header, exam=recon.ExamCache("exam"))
    gadget = started(recon.CompressChannels(4), context)
    calibration = readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(8, 24))
    for acquisition in calibration:
        acquisition.encoding_space_ref = 1
    (imaging,) = readouts(kspace, lines=[2])

    held = [gadget(a, np.asarray(a.data)) for a in calibration]
    given = gadget(imaging, np.asarray(imaging.data))

    assert held == [None] * len(calibration)
    assert [acquisition for acquisition, _ in given] == [*calibration, imaging]


@pytest.mark.parametrize(
    "flag",
    ["ACQ_IS_NAVIGATION_DATA", "ACQ_IS_RTFEEDBACK_DATA", "ACQ_IS_PHASECORR_DATA"],
)
def test_navigator_and_phase_reference_readouts_take_the_virtual_channels_in_their_place(
    flag,
):
    _, _, kspace = coil_phantom(8, MATRIX)
    gadget = started(recon.CompressChannels(4), streaming_context())
    (navigator,) = readouts(kspace, flag, lines=[0])
    calibration = readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(8, 24))
    (imaging,) = readouts(kspace, lines=[2])

    assert gadget(navigator, np.asarray(navigator.data)) is None
    for readout in calibration:
        assert gadget(readout, np.asarray(readout.data)) is None
    given = gadget(imaging, np.asarray(imaging.data))
    (later,) = readouts(kspace, flag, lines=[0])
    projected = gadget(later, np.asarray(later.data))

    assert [acquisition for acquisition, _ in given] == [
        navigator,
        *calibration,
        imaging,
    ]
    assert all(data.shape == (4, MATRIX) for _, data in given)
    assert projected.shape == (4, MATRIX)


def test_navigators_ahead_of_an_uncalibrated_stream_are_given_on_projected_at_its_centre():
    _, _, kspace = coil_phantom(8, MATRIX)
    gadget = started(recon.CompressChannels(4), streaming_context())
    (navigator,) = readouts(kspace, "ACQ_IS_NAVIGATION_DATA", lines=[0])
    lines = readouts(kspace, lines=range(MATRIX // 2 + 1))

    assert gadget(navigator, np.asarray(navigator.data)) is None
    *held, given = [gadget(a, np.asarray(a.data)) for a in lines]

    assert all(out is None for out in held)
    assert [acquisition for acquisition, _ in given] == [navigator, *lines]
    assert all(data.shape == (4, MATRIX) for _, data in given)


def test_readouts_held_when_the_stream_ends_reach_their_unit_projected(device):
    _, _, kspace = coil_phantom(8, MATRIX)
    plugin = stream_plugin(gadgets=[recon.CompressChannels(4)])
    calibration = readouts(
        kspace,
        "ACQ_IS_PARALLEL_CALIBRATION",
        lines=range(8, 24),
        last=("ACQ_LAST_IN_SLICE",),
    )

    context = play(plugin, calibration_header(8, MATRIX), calibration, device=device)

    (unit,) = plugin.results
    assert unit.ref.coils == 4
    assert len(unit.acquisitions) == 16
    assert context.coil_compression.n_virtual == 4


def test_a_unit_of_streamed_readouts_holds_the_virtual_channels_in_arrival_order(
    device,
):
    _, _, kspace = coil_phantom(8, MATRIX)
    plugin = stream_plugin(gadgets=[recon.CompressChannels(4)])
    acquisitions = led_by_calibration(kspace)

    play(plugin, calibration_header(8, MATRIX), acquisitions, device=device)

    (unit,) = plugin.results
    assert unit.data.coils == 4
    assert unit.acquisitions == acquisitions
    assert unit.data.mask.all()


def _readout_varying_array(coils=8, lines=24, columns=32, seed=0):
    """Coils each seeing one stretch of the readout, with a smooth object: (sensitivities (c, y, x), object (y, x))."""
    rng = np.random.default_rng(seed)
    x = np.arange(columns)
    centres = np.linspace(0, columns - 1, coils)
    sens = np.exp(-((x[None, :] - centres[:, None]) ** 2) / 30.0)[:, None, :] * np.exp(
        1j * rng.uniform(0, 2 * np.pi, (coils, 1, 1))
    )
    sens = sens * (1 + 0.3 * np.cos(np.arange(lines) / lines * np.pi))[None, :, None]
    obj = rng.standard_normal((lines, columns)) + 1j * rng.standard_normal(
        (lines, columns)
    )
    return sens.astype(np.complex64), obj.astype(np.complex64)


def _readout_kspace(image):
    import torch
    from bartorch import fft

    return fft(torch.from_numpy(np.ascontiguousarray(image)), -1, unitary=True).numpy()


def test_a_geometric_basis_keeps_more_of_an_array_that_varies_along_the_readout_than_one_svd_basis():
    from pulserver.recon._calibration import (
        basis_of,
        geometric_basis_of,
        projected_readout,
    )

    sens, obj = _readout_varying_array()
    lines = _readout_kspace(sens * obj[None])
    kept = {}
    for name, basis in (
        ("svd", basis_of(lines.reshape(lines.shape[0], -1), 3)),
        ("geometric", geometric_basis_of(lines, 3)),
    ):
        projected = np.stack(
            [projected_readout(lines[:, j], basis) for j in range(lines.shape[1])], 1
        )
        kept[name] = np.sum(np.abs(projected) ** 2) / np.sum(np.abs(lines) ** 2)

    assert kept["geometric"] > 0.99
    assert kept["geometric"] > kept["svd"] + 0.1


def test_geometrically_projected_kspace_is_the_kspace_of_the_object_seen_by_the_projected_maps():
    from pulserver.recon._calibration import (
        _projected,
        geometric_basis_of,
        projected_readout,
    )

    sens, obj = _readout_varying_array()
    lines = _readout_kspace(sens * obj[None])
    basis = geometric_basis_of(lines, 3)
    projected = np.stack(
        [projected_readout(lines[:, j], basis) for j in range(lines.shape[1])], 1
    )
    expected = _readout_kspace(_projected(sens, basis) * obj[None])

    assert relative_difference(projected, expected) < ROUND_OFF


def test_a_ramp_sampled_readout_projected_geometrically_resamples_to_the_projected_grid_readout():
    from pulserver.recon._calibration import geometric_basis_of, projected_readout

    rng = np.random.default_rng(1)
    sens, obj = _readout_varying_array()
    basis = geometric_basis_of(_readout_kspace(sens * obj[None]), 3)
    samples, columns = 48, sens.shape[-1]
    resample = (
        rng.standard_normal((samples, columns))
        + 1j * rng.standard_normal((samples, columns))
    ).astype(np.complex64)
    raw = (
        rng.standard_normal((sens.shape[0], samples))
        + 1j * rng.standard_normal((sens.shape[0], samples))
    ).astype(np.complex64)

    for reverse in (False, True):
        on_grid = raw @ resample
        forward = on_grid[:, ::-1] if reverse else on_grid
        expected = projected_readout(forward, basis)
        expected = expected[:, ::-1] if reverse else expected
        compressed = projected_readout(raw, basis, (resample, reverse))

        assert relative_difference(compressed @ resample, expected) < 1e-4


@pytest.mark.parametrize("batched", [False, True])
def test_a_ramp_sampled_readout_projected_onto_its_grid_is_the_grid_readout_of_its_projection(
    batched,
):
    from pulserver.recon._calibration import (
        OnGrid,
        geometric_basis_of,
        projected_readout,
        projected_readouts,
    )

    rng = np.random.default_rng(2)
    sens, obj = _readout_varying_array()
    basis = geometric_basis_of(_readout_kspace(sens * obj[None]), 3)
    samples, columns = 48, sens.shape[-1]
    resample = (
        rng.standard_normal((samples, columns))
        + 1j * rng.standard_normal((samples, columns))
    ).astype(np.complex64)
    raw = (
        rng.standard_normal((sens.shape[0], samples))
        + 1j * rng.standard_normal((sens.shape[0], samples))
    ).astype(np.complex64)

    for reverse in (False, True):
        expected = projected_readout(raw, basis, (resample, reverse)) @ resample
        if batched:
            (gridded,) = projected_readouts([raw], basis, [(resample, reverse, True)])
        else:
            gridded = projected_readout(raw, basis, (resample, reverse, True))

        assert isinstance(gridded, OnGrid)
        assert gridded.shape[-1] == columns
        assert relative_difference(np.asarray(gridded), expected) < 1e-4


def test_neighbouring_geometric_bases_give_each_virtual_channel_a_smooth_sensitivity_along_the_readout():
    from pulserver.recon._calibration import _projected, geometric_basis_of

    sens, obj = _readout_varying_array()
    basis = geometric_basis_of(_readout_kspace(sens * obj[None]), 3)
    virtual = _projected(sens, basis)[:, sens.shape[1] // 2]
    steps = np.abs(np.diff(virtual, axis=-1)).max()

    assert steps < 0.5 * np.abs(virtual).max()


def test_a_geometric_projection_of_each_readout_is_barts_geometric_ccapply():
    import torch
    from bartorch.tools import _calib

    from pulserver.recon._calibration import geometric_basis_of, projected_readout

    sens, obj = _readout_varying_array()
    lines = _readout_kspace(sens * obj[None])
    basis = geometric_basis_of(lines, 3)
    compression = _calib.cc(
        torch.from_numpy(lines).reshape(lines.shape[0], 1, *lines.shape[1:]),
        channels=3,
        matrix=True,
        all_data=True,
        geometric=True,
    )
    bart = _calib.ccapply(
        torch.from_numpy(lines).reshape(lines.shape[0], 1, *lines.shape[1:]),
        compression,
        channels=3,
        geometric=True,
    ).numpy()[:, 0]
    ours = np.stack(
        [projected_readout(lines[:, j], basis) for j in range(lines.shape[1])], 1
    )

    assert relative_difference(ours, bart) < 1e-5


def test_a_geometric_basis_is_refused_a_readout_of_another_length():
    from pulserver.recon._calibration import geometric_basis_of, projected_readout

    sens, obj = _readout_varying_array()
    basis = geometric_basis_of(_readout_kspace(sens * obj[None]), 3)

    with pytest.raises(ValueError, match="geometric basis"):
        projected_readout(np.ones((sens.shape[0], 10), np.complex64), basis)


def test_a_non_cartesian_stream_with_no_calibration_takes_its_basis_from_its_leading_readouts():
    _, _, kspace = coil_phantom(8, MATRIX)
    context = streaming_context(trajectory="radial")
    gadget = started(recon.CompressChannels(3, leading=ACS), context)
    acquisitions = acs_readouts(kspace, acs=ACS)

    held = [gadget(a, np.asarray(a.data)) for a in acquisitions[: ACS - 1]]
    given = gadget(acquisitions[ACS - 1], np.asarray(acquisitions[ACS - 1].data))

    assert held == [None] * (ACS - 1)
    assert [acquisition for acquisition, _ in given] == acquisitions[:ACS]
    samples = np.concatenate([np.asarray(a.data) for a in acquisitions[:ACS]], axis=1)
    eigenvalues = np.sort(np.linalg.eigvalsh(samples @ samples.conj().T))[::-1][:3]
    virtual = context.coil_compression.matrix[:3].conj() @ samples
    np.testing.assert_allclose(
        np.real(np.diag(virtual @ virtual.conj().T)), eigenvalues, rtol=1e-3
    )
    later = acquisitions[ACS]
    assert gadget(later, np.asarray(later.data)).shape == (3, MATRIX)


def test_leading_readouts_held_when_a_non_cartesian_stream_ends_are_given_on_projected():
    _, _, kspace = coil_phantom(8, MATRIX)
    gadget = started(
        recon.CompressChannels(4, leading=10**6), streaming_context(trajectory="radial")
    )
    acquisitions = acs_readouts(kspace, acs=ACS)

    assert all(gadget(a, np.asarray(a.data)) is None for a in acquisitions)
    given = gadget.release()

    assert [acquisition for acquisition, _ in given] == acquisitions
    assert all(readout.shape == (4, MATRIX) for _, readout in given)


def _readout_array_at(positions, coils=8, lines=24, seed=0):
    """``_readout_varying_array``'s coils at ``positions`` along the readout, in the units of its 32 columns: (sensitivities (c, y, x), object (y, x))."""
    rng = np.random.default_rng(seed)
    centres = np.linspace(0, 31, coils)
    sens = np.exp(-((positions[None, :] - centres[:, None]) ** 2) / 30.0)[
        :, None, :
    ] * np.exp(1j * rng.uniform(0, 2 * np.pi, (coils, 1, 1)))
    sens = sens * (1 + 0.3 * np.cos(np.arange(lines) / lines * np.pi))[None, :, None]
    obj = rng.standard_normal((lines, positions.size)) + 1j * rng.standard_normal(
        (lines, positions.size)
    )
    return sens.astype(np.complex64), obj.astype(np.complex64)


def test_a_geometric_basis_resampled_onto_a_coarser_grid_gives_the_virtual_channels_of_the_same_positions():
    """20 columns over the 32-column grid's extent: each projection is orthonormal and sees the coils as the basis does at that position."""
    from pulserver.recon._calibration import (
        _projected,
        geometric_basis_of,
        geometric_basis_on,
    )

    fine = np.arange(32, dtype=float)
    sens, obj = _readout_array_at(fine)
    basis = geometric_basis_of(_readout_kspace(sens * obj[None]), 3)
    coarse = (np.arange(20) - 10) * 32 / 20 + 16
    resampled = geometric_basis_on(basis, 230.0, 20, 230.0)
    coarse_sens, _ = _readout_array_at(coarse)

    gram = resampled.matrix @ resampled.matrix.conj().transpose(0, 2, 1)
    np.testing.assert_allclose(gram, np.broadcast_to(np.eye(3), gram.shape), atol=1e-5)
    seen = _projected(coarse_sens, resampled)
    nearest = np.clip(np.round(coarse).astype(int), 0, 31)
    expected = _projected(sens, basis)[..., nearest]
    assert relative_difference(seen, expected) < 0.08


def test_a_readout_on_another_grid_than_the_basis_is_projected_by_the_basis_on_its_grid():
    """A field pair's 20-column readout (space 1) after a 32-column calibration (space 0), both over 230 mm."""
    from pulserver.recon._calibration import geometric_basis_on, projected_readout

    sens, obj = _readout_varying_array()
    kspace = _readout_kspace(sens * obj[None])
    gadget = started(
        recon.CompressChannels(3, geometric=True), streaming_context(coils=8)
    )
    gadget.geometry = {0: (32, 230.0), 1: (20, 230.0)}.get
    calibration = readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(24))
    for acquisition in calibration:
        gadget(acquisition, np.asarray(acquisition.data))
    gadget.release()
    pair = readouts(np.ones((8, 1, 20), np.complex64), lines=[0])[0]
    pair.encoding_space_ref = 1
    data = np.random.default_rng(2).standard_normal((8, 20)).astype(np.complex64)

    projected = gadget(pair, data)

    on_grid = geometric_basis_on(gadget.context.coil_compression, 230.0, 20, 230.0)
    np.testing.assert_allclose(
        projected, projected_readout(data, on_grid), rtol=1e-5, atol=1e-6
    )


def test_a_readout_on_another_grid_is_refused_without_the_geometry_of_its_space():
    sens, obj = _readout_varying_array()
    kspace = _readout_kspace(sens * obj[None])
    gadget = started(
        recon.CompressChannels(3, geometric=True), streaming_context(coils=8)
    )
    for acquisition in readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(24)):
        gadget(acquisition, np.asarray(acquisition.data))
    gadget.release()
    pair = readouts(np.ones((8, 1, 20), np.complex64), lines=[0])[0]

    with pytest.raises(ValueError, match="geometric basis"):
        gadget(pair, np.ones((8, 20), np.complex64))


def _given_on(gadget, acquisitions):
    """Every ``(acquisition, readout)`` the gadget gives on for ``acquisitions``, its held readouts released at the end."""
    given = []
    for acquisition in acquisitions:
        out = gadget(acquisition, np.asarray(acquisition.data))
        if isinstance(out, list):
            given += out
        elif out is not None:
            given.append((acquisition, out))
    return given + gadget.release()


def _ramp_stream(coils=8, columns=32, samples=48, seed=3):
    """Calibration lines on the grid, then ramp-sampled lines of alternating direction with navigators, a noise readout and an image end among them; and the grid of each."""
    rng = np.random.default_rng(seed)
    sens, obj = _readout_varying_array(coils=coils, columns=columns)
    calibration = readouts(
        _readout_kspace(sens * obj[None]),
        "ACQ_IS_PARALLEL_CALIBRATION",
        lines=range(24),
    )
    raw = (
        rng.standard_normal((coils, 40, samples))
        + 1j * rng.standard_normal((coils, 40, samples))
    ).astype(np.complex64)
    lines = readouts(raw)
    for index in (3, 4, 5, 21, 22, 23):
        lines[index].setFlag(ismrmrd.ACQ_IS_NAVIGATION_DATA)
    lines[12].setFlag(ismrmrd.ACQ_LAST_IN_SLICE)
    lines[30].setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
    resample = (
        rng.standard_normal((samples, columns))
        + 1j * rng.standard_normal((samples, columns))
    ).astype(np.complex64)

    def grid(acquisition, length):
        if length == columns:
            return None
        return resample, acquisition.idx.kspace_encode_step_1 % 2 == 1

    return [*calibration, *lines], grid


@pytest.mark.parametrize("geometric", [False, True])
def test_readouts_projected_in_batches_are_those_projected_one_by_one_in_their_order(
    device, geometric
):
    stream, grid = _ramp_stream()
    given = {}
    for batch in (1, 5):
        context = recon.ReconContext(
            header=calibration_header(8, MATRIX),
            exam=recon.ExamCache("exam"),
            device=device,
        )
        gadget = started(
            recon.CompressChannels(3, geometric=geometric, batch=batch), context
        )
        gadget.grid = grid
        given[batch] = _given_on(gadget, stream)

    one, batched = given[1], given[5]
    assert [a for a, _ in batched] == [a for a, _ in one] == stream
    for (_, expected), (_, readout) in zip(one, batched, strict=True):
        assert readout.shape == expected.shape
        assert relative_difference(readout, expected) < ROUND_OFF


def test_a_batch_is_given_on_at_a_navigator_after_it_at_an_image_end_and_when_full():
    _, _, kspace = coil_phantom(8, MATRIX)
    gadget = started(recon.CompressChannels(4, batch=3), streaming_context())
    _given_on(
        gadget, readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(8, 24))
    )
    lines = readouts(kspace, lines=range(9))
    lines[2].setFlag(ismrmrd.ACQ_IS_NAVIGATION_DATA)
    lines[8].setFlag(ismrmrd.ACQ_LAST_IN_SLICE)

    given = [gadget(a, np.asarray(a.data)) for a in lines]

    released = [None if out is None else [a for a, _ in out] for out in given]
    assert released == [
        None,
        None,
        lines[:3],
        [lines[3]],
        None,
        None,
        lines[4:7],
        None,
        lines[7:9],
    ]
    assert all(data.shape == (4, MATRIX) for out in given if out for _, data in out)


def test_a_noise_readout_reached_while_readouts_are_batched_is_given_on_after_them():
    _, _, kspace = coil_phantom(8, MATRIX)
    gadget = started(recon.CompressChannels(4, batch=8), streaming_context())
    _given_on(
        gadget, readouts(kspace, "ACQ_IS_PARALLEL_CALIBRATION", lines=range(8, 24))
    )
    lines = readouts(kspace, lines=range(2))
    (noise,) = readouts(kspace, "ACQ_IS_NOISE_MEASUREMENT", lines=[5])

    held = [gadget(a, np.asarray(a.data)) for a in lines]
    given = gadget(noise, np.asarray(noise.data))

    assert held == [None, None]
    assert [a for a, _ in given] == [*lines, noise]
    assert given[-1][1].shape == (8, MATRIX)


def test_a_batch_below_one_readout_is_refused():
    with pytest.raises(ValueError, match="batch"):
        recon.CompressChannels(4, batch=0)
