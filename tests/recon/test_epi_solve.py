"""The EPI reconstruction's coil combination, partial-Fourier solve and stack coil maps."""

from types import SimpleNamespace

import numpy as np
import pytest

bartorch = pytest.importorskip("bartorch")
torch = pytest.importorskip("torch")


def _phantom(shape=(1, 16, 16)):
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    disc = ((y / 6.0) ** 2 + (x / 5.0) ** 2 < 1).astype(np.complex64)
    return disc * np.exp(0.4j * x / shape[-1] + 0.2j * y / shape[-2]).astype(
        np.complex64
    )


def _maps(shape=(1, 16, 16), coils=4):
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    maps = np.stack(
        [
            np.exp(
                -(((y - 4 * np.cos(c)) / 12.0) ** 2 + ((x - 4 * np.sin(c)) / 12.0) ** 2)
            )
            * np.exp(1j * c)
            for c in range(coils)
        ]
    ).astype(np.complex64)
    return maps / np.sqrt((np.abs(maps) ** 2).sum(axis=0, keepdims=True))


def _kspace(image, maps):
    import bartorch

    coils = torch.from_numpy(maps * image[None])
    return bartorch.fft(coils, (-1, -2), unitary=True).reshape(coils.shape)


def test_a_fully_sampled_unit_is_combined_into_the_object_its_maps_weight(device):
    from pulserver.recon.handlers.epi import sense_combined

    image, maps = _phantom(), _maps()
    kspace = _kspace(image, maps).to(device)

    combined = sense_combined(kspace, torch.from_numpy(maps).to(device))

    np.testing.assert_allclose(combined.cpu().numpy(), image, atol=1e-5)


def test_conjugate_gradients_unfold_a_twofold_undersampled_unit(device):
    from pulserver.recon.handlers.epi import cg_sense

    image, maps = _phantom(), _maps(coils=8)
    kspace = _kspace(image, maps)
    sampled = torch.zeros(1, 16, 16, dtype=torch.bool)
    sampled[:, ::2] = True

    solved = cg_sense(kspace * sampled, torch.from_numpy(maps), sampled, 30, device)

    error = np.linalg.norm(solved.numpy() - image) / np.linalg.norm(image)
    assert error < 0.02


def test_the_default_iterations_unfold_a_threefold_undersampled_object_filling_the_field_of_view(
    device,
):
    from pulserver.recon.handlers.epi import EpiRecon, cg_sense

    shape = (1, 48, 48)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    image += 0.5 * ((y / 8.0) ** 2 + ((x - 6) / 3.0) ** 2 < 1)
    maps = _maps(shape, coils=12)
    kspace = _kspace(image, maps)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, 1::3] = True

    solved = cg_sense(
        kspace * sampled,
        torch.from_numpy(maps),
        sampled,
        EpiRecon().iterations,
        device,
    )

    error = np.linalg.norm(solved.numpy() - image) / np.linalg.norm(image)
    assert error < 0.05


def _gradient_echo(shape=(1, 48, 48)):
    """A disc whose phase wraps several times within a few voxels of one spot, as a gradient echo's near an air cavity."""
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    magnitude = ((y / 18.0) ** 2 + (x / 15.0) ** 2 < 1).astype(np.float32)
    cavity = 6 * np.pi * np.exp(-((x**2 + (y - 10) ** 2) / (2 * 3.0**2)))
    return magnitude, cavity, x, y


def epi_module():
    from pulserver.recon.handlers import epi

    return epi


def _partial_fourier(shape, ry=1):
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, shape[1] // 4 :: ry] = True
    return sampled


def _magnitude_error(solved, magnitude):
    residual = np.abs(solved.cpu().numpy()) - magnitude
    return np.linalg.norm(residual) / np.linalg.norm(magnitude)


def test_a_spin_echo_partial_fourier_unit_takes_its_own_smooth_phase(
    device, monkeypatch
):
    from pulserver.recon.handlers.epi import EpiRecon, cg_sense

    monkeypatch.setattr(epi_module(), "PARTIAL_FOURIER_FILL", "margosian")

    shape = (1, 48, 48)
    magnitude, _, x, _ = _gradient_echo(shape)
    image = (magnitude * np.exp(1j * np.pi * (x / 48) ** 2)).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=12))
    sampled = _partial_fourier(shape)
    kspace = _kspace(image, maps.numpy()) * sampled
    plugin = EpiRecon(0.0)

    solved = plugin._solved(kspace, maps, SimpleNamespace(device=device))
    zero_filled = cg_sense(kspace, maps, sampled, plugin.iterations, device)

    assert _magnitude_error(solved, magnitude) < 0.3 * _magnitude_error(
        zero_filled, magnitude
    )


def test_a_gradient_echo_partial_fourier_unit_is_completed_from_the_phase_of_its_own_centre(
    device, monkeypatch
):
    from pulserver.recon.handlers.epi import EpiRecon, cg_sense

    monkeypatch.setattr(epi_module(), "PARTIAL_FOURIER_FILL", "margosian")

    shape = (1, 48, 48)
    magnitude, cavity, x, y = _gradient_echo(shape)
    drift = 0.6 * np.pi * x / 48 - 0.4 * np.pi * y / 48
    image = (magnitude * np.exp(1j * (cavity / 3.0 + drift))).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=12))
    sampled = _partial_fourier(shape)
    kspace = _kspace(image, maps.numpy()) * sampled
    plugin = EpiRecon(0.0)

    solved = plugin._solved(kspace, maps, SimpleNamespace(device=device))
    zero_filled = cg_sense(
        kspace, maps, sampled, plugin.iterations, device, l2=plugin.l2
    )

    assert _magnitude_error(solved, magnitude) < 0.6 * _magnitude_error(
        zero_filled, magnitude
    )


def test_a_linear_partial_fourier_unit_is_zero_filled_by_default_in_one_solve(
    device, monkeypatch
):
    from pulserver.recon.handlers import epi

    shape = (1, 48, 48)
    magnitude, cavity, _, _ = _gradient_echo(shape)
    image = (magnitude * np.exp(1j * cavity / 3.0)).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=12))
    sampled = _partial_fourier(shape)
    kspace = _kspace(image, maps.numpy()) * sampled
    plugin = epi.EpiRecon(0.0)

    def refused(*args, **kwargs):
        raise AssertionError("a zero-filled unit runs no constrained solve")

    monkeypatch.setattr(epi, "pics_image", refused)
    solved = plugin._solved(kspace, maps, SimpleNamespace(device=device))
    steps, _ = plugin._steps(False, True)
    lattice = torch.ones_like(sampled)
    zero_filled = epi.cg_sense(kspace, maps, lattice, steps, device, l2=plugin.l2)

    assert torch.allclose(solved.cpu(), zero_filled.cpu(), atol=1e-5)


@pytest.mark.parametrize("solver", ["unfold", "cg"])
def test_a_linear_unit_is_solved_by_its_linear_solver(device, monkeypatch, solver):
    from pulserver.recon.handlers import epi

    shape = (1, 48, 48)
    magnitude, cavity, _, _ = _gradient_echo(shape)
    image = (magnitude * np.exp(1j * cavity / 3.0)).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=12))
    sampled = _partial_fourier(shape, ry=2)
    sampled[:, : shape[1] // 4 : 2] = True
    kspace = _kspace(image, maps.numpy()) * sampled
    monkeypatch.setattr(epi, "EPI_LINEAR_SOLVER", solver)
    plugin = epi.EpiRecon(0.0)

    solved = plugin._solved(kspace, maps, SimpleNamespace(device=device))
    steps, _ = plugin._steps(False, True)
    reference = epi.cg_sense(kspace, maps, sampled, steps, device, l2=plugin.l2)

    unfoldings = list(getattr(plugin, "_unfoldings", {}).values())
    assert (unfoldings != [] and unfoldings[0] is not None) == (solver == "unfold")
    assert torch.allclose(solved.cpu(), reference.cpu(), atol=1e-4)


def test_the_unfoldings_of_alternating_slice_groups_are_each_built_once(
    device, monkeypatch
):
    from bartorch import apps

    from pulserver.recon.handlers import epi

    shape = (1, 32, 32)
    magnitude, _, _, _ = _gradient_echo(shape)
    image = magnitude.astype(np.complex64)
    groups = [torch.from_numpy(_maps(shape, coils=8)) for _ in range(2)]
    groups[1] = groups[1].roll(5, -1)
    sampled = _partial_fourier(shape, ry=2)
    sampled[:, : shape[1] // 4 : 2] = True
    built = []
    real = apps.SenseUnfolding

    def counted(*args, **kwargs):
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(apps, "SenseUnfolding", counted)
    plugin = epi.EpiRecon(0.0)
    for maps in groups * 3:
        kspace = _kspace(image, maps.numpy()) * sampled
        plugin._solved(kspace, maps, SimpleNamespace(device=device))

    assert len(built) == 2


def test_a_slices_unit_is_unfolded_by_its_own_maps_when_another_slices_maps_held_the_same_storage(
    device,
):
    from pulserver.recon.handlers import epi

    shape = (1, 32, 32)
    magnitude, _, _, _ = _gradient_echo(shape)
    image = magnitude.astype(np.complex64)
    first = torch.from_numpy(_maps(shape, coils=8))
    second = first.roll(9, -1).roll(5, -2)
    sampled = _partial_fourier(shape, ry=2)
    sampled[:, : shape[1] // 4 : 2] = True
    storage = torch.empty_like(first)
    plugin = epi.EpiRecon(0.0)
    for maps in (first, second):
        storage.copy_(maps)
        kspace = _kspace(image, maps.numpy()) * sampled
        solved = plugin._solved(kspace, storage, SimpleNamespace(device=device))
    alone = epi.EpiRecon(0.0)._solved(
        _kspace(image, second.numpy()) * sampled, second, SimpleNamespace(device=device)
    )

    assert torch.allclose(solved.cpu(), alone.cpu(), atol=1e-5)


def test_a_partial_fourier_unit_whose_phase_wraps_near_a_cavity_still_fills_its_unsampled_lines(
    device, monkeypatch
):
    import bartorch

    from pulserver.recon.handlers.epi import EpiRecon

    monkeypatch.setattr(epi_module(), "PARTIAL_FOURIER_FILL", "margosian")

    shape = (1, 48, 48)
    magnitude, cavity, _, _ = _gradient_echo(shape)
    image = (magnitude * np.exp(1j * cavity)).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=12))
    sampled = _partial_fourier(shape)
    kspace = _kspace(image, maps.numpy()) * sampled

    solved = EpiRecon(0.0)._solved(kspace, maps, SimpleNamespace(device=device))

    filled = bartorch.fft(solved.cpu(), (-1, -2), unitary=True).reshape(shape)
    unsampled = ~sampled.numpy()
    assert np.linalg.norm(filled.numpy()[unsampled]) > 0.1 * np.linalg.norm(
        filled.numpy()[~unsampled]
    )


@pytest.mark.parametrize(
    ("rows", "fills"),
    [(range(16), True), (range(5, 16), True), (range(0, 16, 2), False)],
    ids=["full", "partial Fourier", "undersampled"],
)
def test_a_unit_fills_its_acquired_range_only_when_no_line_inside_it_is_missing(
    rows, fills
):
    from pulserver.recon.handlers.epi import _fills_acquired_range

    sampled = np.zeros((1, 16, 16), dtype=bool)
    sampled[:, list(rows)] = True

    assert _fills_acquired_range(sampled) is fills


def _calibration_unit(location, kspace, position):

    reference = SimpleNamespace(
        position=(0.0, 0.0, position),
        slice_dir=(0.0, 0.0, 1.0),
        read_dir=(1.0, 0.0, 0.0),
        phase_dir=(0.0, 1.0, 0.0),
        patient_table_position=(0.0, 0.0, 0.0),
    )
    space = SimpleNamespace(
        index=0,
        cartesian=True,
        extents={"partition": 1, "phase_encode": kspace.shape[1]},
        recon_fov=(0.005, 0.2, 0.2),
        recon_matrix=(1, kspace.shape[1], kspace.shape[2]),
    )
    ref = SimpleNamespace(
        space=space,
        kspace=kspace,
        axes=("coil", "phase_encode", "readout"),
        origin={"phase_encode": 0},
        coils=kspace.shape[0],
        reference=reference,
    )
    return SimpleNamespace(data=None, ref=ref, counters={"slice": location, "set": 0})


def test_the_stack_maps_are_estimated_once_in_slice_position_order_and_stored_per_slice():
    from pulserver.recon import ReconContext, volume_coil_maps

    context = ReconContext.offline()
    calls = []

    def estimate(kspace):
        calls.append(tuple(kspace.shape))
        # The image of each plane along the stack, in stacking order.
        import bartorch

        planes = bartorch.fft(kspace, (1,), inverse=True, unitary=True)
        return planes.reshape(kspace.shape)

    plane = np.ones((2, 4, 4), np.complex64)
    units = [
        _calibration_unit(location, plane * (location + 1), position)
        for location, position in ((0, 10.0), (1, -10.0), (2, 0.0))
    ]

    volume_coil_maps(context, units, estimate=estimate)

    assert calls == [(2, 3, 4, 4)]
    for location in range(3):
        stored = context.coil_maps[location].maps
        np.testing.assert_allclose(stored, plane * (location + 1), atol=1e-5)


def _multiband(device, coils=8, grid=(24, 24), maps_out=None):
    """Two bands' single-slice k-space and their blipped-CAIPI partition volume; each band's maps are appended to ``maps_out``."""
    import bartorch

    image = _phantom((1, *grid))[0]
    shifted = np.roll(image, 5, axis=-1) * 0.7
    maps = _maps((1, *grid), coils)[:, 0]
    other = np.roll(maps, coils // 2, axis=0) * np.exp(
        1.1j * np.arange(grid[1]) / grid[1]
    )
    if maps_out is not None:
        maps_out += [maps, other.astype(np.complex64)]
    singles = torch.stack(
        [_kspace(image, maps), _kspace(shifted, other.astype(np.complex64))]
    ).to(device)
    unit = torch.eye(2, dtype=torch.complex64, device=device)
    weights = bartorch.fft(unit, (1,), unitary=True).reshape(2, 2)
    volume = torch.zeros(coils, 2, *grid, dtype=torch.complex64, device=device)
    for line in range(grid[0]):
        encode = line % 2
        volume[:, encode, line] = (
            weights[:, encode, None, None] * singles[:, :, line]
        ).sum(0)
    return singles, volume


def _band_unit(position, partitions=2):
    reference = SimpleNamespace(
        position=(0.0, 0.0, position), slice_dir=(0.0, 0.0, 1.0)
    )
    space = SimpleNamespace(recon_fov=(0.005 * partitions, 0.2, 0.2))
    buffer = SimpleNamespace(reference=reference, space=space)
    return SimpleNamespace(data=buffer, counters={"set": 1})


def test_the_band_planes_stack_the_slices_at_each_band_position_preferring_the_unit_set():
    from pulserver.recon.handlers.epi import _band_planes

    plane = np.ones((3, 4, 4), np.complex64)
    stored = [
        (0, -2.5, plane * 1),
        (0, 2.5, plane * 2),
        (1, 2.5, plane * 3),
    ]

    planes = _band_planes(stored, _band_unit(2.5), (3, 2, 4, 4))

    assert planes.shape == (3, 2, 4, 4)
    np.testing.assert_array_equal(planes[0, :, 0, 0], [1, 3])


def test_the_band_planes_are_absent_when_a_band_slice_was_not_calibrated():
    from pulserver.recon.handlers.epi import _band_planes

    stored = [(0, -2.5, np.ones((3, 4, 4), np.complex64))]

    assert _band_planes(stored, _band_unit(2.5), (3, 2, 4, 4)) is None


def _calibrated_plugin(singles=None, **arguments):
    """An EPI reconstruction whose stream calibrated the slices at -2.5 and 2.5 mm."""
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi

    context = ReconContext.offline()
    plugin = epi.EpiRecon(
        gradient_unwarp=False, intensity_correction=False, **arguments
    )
    plugin.startup(context)
    planes = (None, None) if singles is None else singles.numpy()
    plugin.slice_calibrations = [(0, -2.5, planes[0]), (0, 2.5, planes[1])]
    return plugin, context


def test_each_band_of_a_multiband_unit_is_fermi_filtered_in_its_own_plane():
    """Filtered across the stack, each band of an MB2 unit took in a quarter of the other: two slices superimposed."""
    from pulserver.recon._correct import fermi_filtered

    maps = []
    singles, volume = _multiband("cpu", maps_out=maps)
    maps = torch.from_numpy(np.stack(maps, axis=1))
    images = {}
    for kspace_filter in (False, True):
        plugin, context = _calibrated_plugin(singles, kspace_filter=kspace_filter)
        plugin._maps = lambda context, data, volume: maps
        images[kspace_filter] = plugin.image(
            volume.numpy(), tuple(volume.shape[1:]), context, _band_unit(2.5)
        )

    for band in range(2):
        np.testing.assert_allclose(
            images[True][band],
            fermi_filtered(images[False][band]),
            atol=1e-6 * float(np.abs(images[False]).max()),
        )


def _caipi(ry, coils=6, grid=(48, 48)):
    """Two bands of steep sensitivities and their blipped-CAIPI partition volume, ``ry``-fold undersampled with partial Fourier 3/4.

    Returns the bands, their maps, their single-band calibration (the central
    third of k-space) and the volume.
    """

    y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in grid), indexing="ij")
    first = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1) + 0.5 * (
        ((y - 6) / 5.0) ** 2 + ((x + 5) / 3.0) ** 2 < 1
    )
    second = ((y / 18.0) ** 2 + (x / 19.0) ** 2 < 1) - 0.4 * (
        ((y + 6) / 3.0) ** 2 + ((x - 4) / 6.0) ** 2 < 1
    )
    phase = np.exp(1j * (0.6 * np.sin(x / 7.0) + 0.4 * y / grid[0]))
    bands = (np.stack([first, second]) * phase).astype(np.complex64)
    steep = _steep_maps(grid, coils)
    maps = np.stack(
        [steep, np.roll(steep, 1, axis=0) * np.exp(1j * x / grid[1])], axis=1
    ).astype(np.complex64)
    return _caipi_of(bands, maps, ry)


def _caipi_of(bands, maps, ry):
    """``bands`` received by ``maps`` and read as the blipped-CAIPI volume of :func:`_caipi`."""
    import bartorch

    coils, grid = maps.shape[0], bands.shape[1:]
    singles = _kspace(bands, maps).transpose(0, 1)
    weights = bartorch.fft(
        torch.eye(2, dtype=torch.complex64), (1,), unitary=True
    ).reshape(2, 2)
    volume = torch.zeros(coils, 2, *grid, dtype=torch.complex64)
    centre = grid[0] // 2
    for line in range(grid[0] // 4, grid[0]):
        if (line - centre) % ry == 0:
            # The band encode steps by one partition every ry lines, the
            # CAIPI shift epi2D_sequence plays at MB2.
            encode = (1 + (line - centre) // ry) % 2
            volume[:, encode, line] = (
                weights[:, encode, None, None] * singles[:, :, line]
            ).sum(0)
    calibration = torch.zeros_like(singles)
    calibration[:, :, grid[0] // 3 : 2 * grid[0] // 3] = singles[
        :, :, grid[0] // 3 : 2 * grid[0] // 3
    ]
    return bands, maps, calibration, volume


@pytest.mark.parametrize(("ry", "bound"), [(3, 0.25), (4, 0.3)])
def test_a_caipi_multiband_unit_beyond_twofold_in_plane_is_unfolded_by_one_wavelet_solve_of_its_bands(
    ry, bound, monkeypatch
):
    """Separated first by split-slice GRAPPA and solved band by band, its bands erred by 0.34 of their norm at R3 and by 1.1 at R4."""
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "EPI_SOLVE", "wavelet")
    bands, maps, calibration, volume = _caipi(ry)
    plugin, context = _calibrated_plugin(calibration, kspace_filter=False)
    plugin._maps = lambda context, data, volume: torch.from_numpy(maps)
    plugin.phase_references[0] = torch.from_numpy(bands)
    unit = _band_unit(2.5)
    unit.counters = {"set": 0, "slice": 0}

    image = plugin.image(volume.numpy(), tuple(volume.shape[1:]), context, unit)

    for band in range(2):
        error = np.linalg.norm(np.abs(image[band]) - np.abs(bands[band]))
        assert error / np.linalg.norm(bands[band]) < bound


@pytest.mark.parametrize(("ry", "bound"), [(3, 0.3), (4, 0.4)])
def test_a_caipi_multiband_unit_beyond_twofold_in_plane_is_unfolded_by_one_linear_solve_better_than_split_slice_grappa(
    ry, bound
):
    """Split-slice GRAPPA, band by band, erred by 0.34 of the bands' norm at R3 and by 1.1 at R4."""
    bands, maps, calibration, volume = _caipi(ry)
    plugin, context = _calibrated_plugin(calibration, kspace_filter=False)
    plugin._maps = lambda context, data, volume: torch.from_numpy(maps)
    plugin.phase_references[0] = torch.from_numpy(bands)
    unit = _band_unit(2.5)
    unit.counters = {"set": 0, "slice": 0}

    image = plugin.image(volume.numpy(), tuple(volume.shape[1:]), context, unit)

    for band in range(2):
        error = np.linalg.norm(np.abs(image[band]) - np.abs(bands[band]))
        assert error / np.linalg.norm(bands[band]) < bound


def test_a_unit_whose_wavelet_is_not_stated_is_solved_linearly_in_the_linear_steps():
    from pulserver.recon.handlers import epi

    plugin = epi.EpiRecon()
    volume = torch.zeros((2, 2, 16, 8), dtype=torch.complex64)
    volume[:, :, ::2] = 1.0

    assert plugin._wavelet(volume, bands=True) == 0.0
    assert plugin._steps(False, True) == (epi.EPI_LINEAR_ITERATIONS,) * 2
    assert plugin._steps(True, True) == (epi.EPI_LINEAR_ITERATIONS,) * 2
    assert plugin.l2 == epi.EPI_LINEAR_L2


def test_the_linear_solve_of_a_multiband_unit_reads_a_signal_change_in_proportion_to_it():
    bands, maps, calibration, volume = _caipi(3)
    plugin, context = _calibrated_plugin(calibration, kspace_filter=False)
    plugin._maps = lambda context, data, volume: torch.from_numpy(maps)
    plugin.phase_references[0] = torch.from_numpy(bands)
    unit = _band_unit(2.5)
    unit.counters = {"set": 0, "slice": 0}
    spot = np.zeros(bands.shape, np.complex64)
    spot[0, 20:23, 10:13] = 0.05 * bands[0, 20:23, 10:13]
    _, _, _, moved = _caipi_of(bands + spot, maps, 3)

    still = plugin.image(volume.numpy(), tuple(volume.shape[1:]), context, unit)
    changed = plugin.image(moved.numpy(), tuple(volume.shape[1:]), context, unit)
    twice = plugin.image(
        (2 * moved - volume).numpy(), tuple(volume.shape[1:]), context, unit
    )

    assert np.linalg.norm(
        (twice - still) - 2 * (changed - still)
    ) < 0.05 * np.linalg.norm(changed - still)


def test_the_bands_of_a_multiband_unit_are_unwarped_and_divided_by_a_field_each_in_its_plane():
    plugin, context = _calibrated_plugin()
    calls = []

    class Corrections:
        intensity = None

        def unwarped(self, image, context, data, planes=None):
            calls.append(("unwarped", planes))
            return image

        def applied(self):
            return []

        def intensity_corrected(self, results, data, by_plane=False):
            calls.append(("intensity_corrected", by_plane))
            return results

    plugin.corrections = Corrections()
    image = np.ones((2, 4, 4), np.float32)

    plugin._results(context, _band_unit(2.5), image)
    # A slab: its partitions lie on no calibrated slice.
    plugin._results(context, _band_unit(12.5), image)

    assert calls == [
        ("unwarped", [-2.5, 2.5]),
        ("intensity_corrected", True),
        ("unwarped", None),
        ("intensity_corrected", False),
    ]


def test_each_calibration_slice_of_a_stack_is_fitted_its_own_maps(monkeypatch):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi

    calls = []

    def estimate(kspace, *args, **kwargs):
        calls.append(tuple(kspace.shape))
        return kspace.new_ones(kspace.shape)

    monkeypatch.setattr(epi, "nlinv_estimate", estimate)
    context = ReconContext.offline()
    plugin = epi.EpiRecon(
        gradient_unwarp=False, intensity_correction=False, kspace_filter=False
    )
    plugin.startup(context)
    plane = np.ones((2, 4, 4), np.complex64)
    units = [
        _calibration_unit(location, plane, position)
        for location, position in ((0, 10.0), (1, -10.0), (2, 0.0))
    ]
    for unit in units:
        unit.ref.mask = np.ones(plane.shape[1:], bool)
    plugin.calibrations = {0: units}

    plugin._calibrate(context)

    assert len(calls) == 3
    assert all(int(np.prod(shape[1:-2])) == 1 for shape in calls)
    assert sorted(context.coil_maps) == [0, 1, 2]
    assert len(plugin.slice_calibrations) == 3


@pytest.mark.parametrize(
    ("shape", "pole"),
    [((2, 4, 4, 4), {"phase_pole": False}), ((2, 1, 4, 4), {}), ((2, 4, 4), {})],
)
def test_a_calibration_is_fitted_at_the_epi_sobolev_weight_and_a_slab_without_phase_poles(
    monkeypatch, shape, pole
):
    from pulserver.recon.handlers import epi

    given = {}
    monkeypatch.setattr(
        epi, "nlinv_estimate", lambda kspace, **options: given.update(options)
    )
    monkeypatch.setattr(epi, "EPI_SOBOLEV", 1.0)

    epi.epi_nlinv_estimate(np.ones(shape, np.complex64))

    assert given == {"sobolev": 1.0, **pole}


@pytest.mark.parametrize(
    ("wavelet", "partitions", "bands", "expected"),
    [
        (None, 2, True, "EPI_WAVELET_MULTIBAND"),
        (None, 1, False, "EPI_WAVELET_SLICE"),
        (0.0, 4, False, 0.0),
        (0.0, 2, True, 0.0),
    ],
)
def test_an_undersampled_unit_takes_the_wavelet_of_a_slab_multiband_unit_or_slice_unless_one_is_given(
    wavelet, partitions, bands, expected, monkeypatch
):
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "EPI_SOLVE", "wavelet")

    plugin = epi.EpiRecon(wavelet)
    volume = np.zeros((2, partitions, 4, 4), np.complex64)

    want = getattr(epi, expected) if isinstance(expected, str) else expected
    assert plugin._wavelet(volume, bands) == want


@pytest.mark.parametrize(
    ("ry", "rz", "expected"),
    [
        (2, 2, "EPI_WAVELET_SLICE"),
        (4, 1, "EPI_WAVELET_SLICE"),
        (3, 2, "EPI_WAVELET_SLICE"),
        (2, 4, "EPI_WAVELET_SLICE"),
        (3, 3, "EPI_WAVELET_SLICE"),
    ],
)
def test_a_slab_takes_the_slice_wavelet_at_every_caipi_lattice(
    ry, rz, expected, monkeypatch
):
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "EPI_SOLVE", "wavelet")

    volume = np.zeros((2, 8, 24, 8), np.complex64)
    # A CAIPI lattice over a partial-Fourier extent: the lines before the
    # first read are not counted as skipped.
    for line in range(6, 24, ry):
        volume[:, ((line - 6) // ry) % rz :: rz, line] = 1.0

    assert epi.EpiRecon()._wavelet(volume) == getattr(epi, expected)


@pytest.mark.parametrize(
    ("step", "shots", "expected"),
    [
        (2, 1, "EPI_WAVELET_MULTIBAND"),
        (2, 2, "EPI_WAVELET_SLICE"),
        (2, 3, "EPI_WAVELET_SLICE"),
        (3, 1, "EPI_WAVELET_MULTIBAND_ACCELERATED"),
        (3, 2, "EPI_WAVELET_MULTIBAND_ACCELERATED"),
        (3, 3, "EPI_WAVELET_SLICE"),
    ],
)
def test_a_segmented_multiband_unit_takes_the_slice_wavelet_at_low_acceleration_per_shot(
    step, shots, expected, monkeypatch
):
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "EPI_SOLVE", "wavelet")

    volume = np.zeros((2, 2, 24, 8), np.complex64)
    for line in range(0, 24, step):
        volume[:, (line // step) % 2, line] = 1.0

    assert epi.EpiRecon()._wavelet(volume, True, shots) == getattr(epi, expected)


def test_the_smooth_phase_has_unit_magnitude_and_keeps_a_slowly_varying_phase(device):
    from pulserver.recon.handlers.pics import smooth_phase

    shape = (2, 32, 32)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    slow = 0.5 * np.pi * (x / 16.0) ** 2 - 0.3 * np.pi * y / 16.0
    image = np.exp(-((x / 40.0) ** 2) - (y / 40.0) ** 2) * np.exp(1j * slow)

    phase = smooth_phase(torch.from_numpy(image.astype(np.complex64)).to(device))

    phase = phase.cpu().numpy()
    np.testing.assert_allclose(np.abs(phase), 1.0, atol=1e-5)
    inside = (np.abs(x) < 10) & (np.abs(y) < 10)
    assert np.abs(np.angle(phase * np.exp(-1j * slow)))[inside].max() < 0.05


def test_a_fast_image_phase_adds_little_to_the_error_of_the_wavelet_solve(device):
    from pulserver.recon.handlers.epi import EpiRecon

    shape = (1, 48, 48)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    magnitude = ((y / 18.0) ** 2 + (x / 15.0) ** 2 < 1).astype(np.float32)
    lobe = np.exp(-((x**2 + (y - 8) ** 2) / (2 * 6.0**2)))
    maps = _maps(shape, coils=12)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, ::3] = True
    plugin = EpiRecon(0.03)

    def error(cycles):
        image = (magnitude * np.exp(1j * cycles * np.pi * lobe)).astype(np.complex64)
        kspace = _kspace(image, maps) * sampled
        solved = plugin._solved(
            kspace, torch.from_numpy(maps), SimpleNamespace(device=device)
        )
        residual = np.abs(solved.cpu().numpy()) - magnitude
        return np.linalg.norm(residual) / np.linalg.norm(magnitude)

    assert error(6) < 1.25 * error(0)


def test_the_wavelet_solve_starts_from_the_conjugate_gradient_image(device):
    from pulserver.recon.handlers.epi import EpiRecon, cg_sense

    shape = (1, 48, 48)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    maps = _maps(shape, coils=12)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, 1::3] = True
    kspace = _kspace(image, maps) * sampled
    plugin = EpiRecon(1e-6, iterations=4)

    solved = plugin._solved(
        kspace, torch.from_numpy(maps), SimpleNamespace(device=device)
    )
    start = cg_sense(kspace, torch.from_numpy(maps), sampled, 4, device)

    error = np.linalg.norm(np.abs(solved.cpu().numpy()) - np.abs(start.numpy()))
    assert error / np.linalg.norm(np.abs(start.numpy())) < 0.05


def test_full_resolution_maps_of_a_threefold_undersampled_slice_follow_steep_coil_sensitivities_on_any_device(
    device,
):
    from pulserver.recon.handlers.epi import full_resolution_maps

    shape = (1, 48, 48)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    image += 0.5 * ((y / 8.0) ** 2 + ((x - 6) / 3.0) ** 2 < 1)
    angles = np.arange(8) * np.pi / 4
    true = np.stack(
        [
            1.0
            / ((y - 24 * np.cos(a)) ** 2 + (x - 20 * np.sin(a)) ** 2 + 9.0) ** 0.75
            * np.exp(1j * a)
            for a in angles
        ]
    ).astype(np.complex64)[:, 0]
    true /= np.sqrt((np.abs(true) ** 2).sum(axis=0, keepdims=True))
    kspace = _kspace(image[0], true)
    sampled = torch.zeros((48, 48), dtype=torch.bool)
    sampled[1::3] = True
    calibration = torch.zeros_like(kspace)
    calibration[:, 12:36] = kspace[:, 12:36]
    smooth = torch.from_numpy(_maps((1, 48, 48), coils=8)[:, 0])

    maps = full_resolution_maps(
        (kspace * sampled).to(device), calibration.to(device), smooth.to(device), device
    )

    assert maps.device.type == device
    maps = maps.cpu().numpy()

    inside = np.abs(image[0]) > 0
    phase = np.exp(1j * np.angle((np.conj(maps) * true).sum(axis=0)))
    error = np.sqrt((np.abs(maps * phase - true) ** 2).sum(axis=0))
    assert np.median(error[inside]) < 0.05


def _steep_maps(shape=(48, 48), coils=8):
    y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    angles = np.arange(coils) * 2 * np.pi / coils
    maps = np.stack(
        [
            1.0
            / ((y - 24 * np.cos(a)) ** 2 + (x - 20 * np.sin(a)) ** 2 + 9.0) ** 0.75
            * np.exp(1j * a)
            for a in angles
        ]
    ).astype(np.complex64)
    return maps / np.sqrt((np.abs(maps) ** 2).sum(axis=0, keepdims=True))


def _missing(maps, true):
    """Fraction of each pixel's true sensitivity that ``maps`` do not hold, whatever their common phase."""
    overlap = np.abs((np.conj(maps) * true).sum(axis=0))
    return np.sqrt(np.clip(1.0 - overlap**2, 0.0, None))


def test_maps_drawn_from_fully_encoded_kspace_are_its_sensitivities_where_there_is_signal():
    from pulserver.recon.handlers.epi import fully_encoded_maps

    y, x = np.meshgrid(*(np.arange(48) - 24,) * 2, indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1) * np.exp(0.3j * np.sin(x / 3.0))
    true = _steep_maps()

    maps = fully_encoded_maps(_kspace(image.astype(np.complex64), true)).numpy()

    np.testing.assert_allclose((np.abs(maps) ** 2).sum(axis=0), 1.0, rtol=1e-5)
    assert _missing(maps, true)[np.abs(image) > 0].max() < 1e-3


def test_maps_drawn_from_fully_encoded_kspace_take_the_sensitivity_of_the_signal_nearby_where_there_is_none():
    import bartorch

    from pulserver.recon.handlers.epi import fully_encoded_maps

    y, x = np.meshgrid(*(np.arange(48) - 24,) * 2, indexing="ij")
    radius = np.sqrt((y / 15.0) ** 2 + (x / 12.0) ** 2)
    image = (radius < 1).astype(np.complex64)
    true = _maps((1, 48, 48), coils=8)[:, 0]
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((8, 48, 48)) + 1j * rng.standard_normal((8, 48, 48))
    kspace = _kspace(image, true) + 1e-3 * torch.from_numpy(noise.astype(np.complex64))

    maps = fully_encoded_maps(kspace).numpy()

    own = bartorch.fft(kspace, (-1, -2), inverse=True, unitary=True).reshape(8, 48, 48)
    own = (own / own.abs().square().sum(dim=0).sqrt()).numpy()
    beside = (radius > 1.05) & (radius < 1.3)
    assert np.median(_missing(own, true)[beside]) > 0.8
    assert np.median(_missing(maps, true)[beside]) < 0.4


def test_maps_drawn_through_a_window_ignore_a_departure_of_the_reference_at_the_pixel_scale():
    from pulserver.recon.handlers.epi import fully_encoded_maps

    y, x = np.meshgrid(*(np.arange(48) - 24,) * 2, indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    true = _steep_maps()
    patch = (np.abs(y) < 6) & (np.abs(x) < 6)
    alternating = (0.3 * patch * (-1.0) ** y).astype(np.complex64)
    other = np.roll(true, 3, axis=0)
    kspace = _kspace(image, true) + _kspace(alternating, other)

    full = fully_encoded_maps(kspace).numpy()
    windowed = fully_encoded_maps(kspace, radius=0.5).numpy()

    assert np.median(_missing(full, true)[patch]) > 0.1
    assert np.median(_missing(windowed, true)[patch]) < 0.02


def test_only_a_header_stating_an_inversion_time_is_an_inversion_recovery_scan():
    from pulserver.recon.handlers.epi import _inverted

    def header(ti):
        return SimpleNamespace(sequenceParameters=SimpleNamespace(TI=ti))

    assert _inverted(header([580.0]))
    assert not _inverted(header([]))
    assert not _inverted(header(None))
    assert not _inverted(SimpleNamespace(sequenceParameters=None))
    assert not _inverted(None)


def test_kspace_missing_a_phase_encode_line_is_not_fully_encoded():
    from pulserver.recon.handlers.epi import fully_encoded

    kspace = _kspace(_phantom()[0], _maps()[:, 0])
    partial = kspace.clone()
    partial[:, 3] = 0

    assert fully_encoded(kspace)
    assert not fully_encoded(partial)


def _reference_unit(unit_set):
    reference = SimpleNamespace(position=(0.0, 0.0, 4.0), slice_dir=(0.0, 0.0, 1.0))
    return SimpleNamespace(
        data=SimpleNamespace(reference=reference),
        counters={"slice": 0, "set": unit_set},
    )


def test_a_slice_takes_the_maps_drawn_from_its_fully_encoded_phase_reference_from_then_on(
    monkeypatch,
):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi

    y, x = np.meshgrid(*(np.arange(48) - 24,) * 2, indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    steep = _steep_maps()
    smooth = torch.from_numpy(_maps((1, 48, 48), coils=8))
    monkeypatch.setattr(epi, "coil_maps", lambda context, data, estimate: smooth)
    context = ReconContext.offline()
    plugin = epi.EpiRecon(
        gradient_unwarp=False, intensity_correction=False, kspace_filter=False
    )
    plugin.startup(context)
    reference = _kspace(image, steep)[:, None]
    imaging = torch.zeros_like(reference)
    imaging[:, :, 1::3] = reference[:, :, 1::3]
    inside = np.abs(image) > 0

    before = plugin._maps(context, _reference_unit(0), imaging)
    drawn = plugin._maps(context, _reference_unit(epi.SBREF_SET), reference)
    after = plugin._maps(context, _reference_unit(0), imaging)

    assert torch.equal(before, smooth)
    assert _missing(drawn[:, 0].numpy(), steep)[inside].max() < 1e-3
    assert after is drawn


def _segmented(phase=None, coils=8, shape=(1, 48, 48), shots=2):
    """A disc read in ``shots`` interleaved shots, shot ``s`` at ``exp(i phase[s])`` times the image; the image, maps, k-space and shot masks."""
    magnitude, _, x, _ = _gradient_echo(shape)
    image = (magnitude * np.exp(0.3j * x / shape[-1])).astype(np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=coils))
    masks = torch.zeros((shots, *shape[:2]), dtype=torch.bool)
    for shot in range(shots):
        masks[shot, :, shot::shots] = True
    phase = np.zeros((shots, *shape)) if phase is None else phase
    kspace = sum(
        _kspace((image * np.exp(1j * phase[shot])).astype(np.complex64), maps.numpy())
        * masks[shot][..., None]
        for shot in range(shots)
    )
    return image, maps, kspace.to(torch.complex64), masks


def _shot_phase(shape=(1, 48, 48), constant=0.9):
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    second = constant + 0.8 * x / shape[-1] - 0.6 * y / shape[-2]
    return np.stack([np.zeros(shape), second]).astype(np.float32)


def test_a_constant_shot_phase_between_grid_points_is_found_closer_than_the_grid_step():
    from pulserver.recon.handlers.epi import SHOT_PHASE_CONSTANTS, shot_constants

    shape = (1, 48, 48)
    true = 1.07
    phase = np.stack([np.zeros(shape), np.full(shape, true)]).astype(np.float32)
    _, maps, kspace, masks = _segmented(phase, shape=shape)

    sampled = masks.any(dim=0)[..., None].expand(kspace.shape[1:])
    found = shot_constants(kspace, maps, sampled, masks, None)

    grid = np.linspace(-np.pi, np.pi, SHOT_PHASE_CONSTANTS, endpoint=False)
    nearest = np.abs(np.angle(np.exp(1j * (grid - true)))).min()
    error = abs(np.angle(np.exp(1j * (float(found[1].flatten()[0]) - true))))
    assert error < 0.5 * nearest


def test_the_phase_a_second_shot_adds_is_fitted_against_a_reference_image():
    from bartorch.tools import shot_phase_basis as phase_basis

    from pulserver.recon.handlers.epi import fit_shot_phases

    phase = _shot_phase()
    image, maps, kspace, masks = _segmented(phase)
    reference = torch.from_numpy(image)
    start = torch.zeros((2, *image.shape))

    fitted = fit_shot_phases(
        kspace, maps, masks, reference, start, phase_basis(image.shape, 3)
    )

    inside = np.abs(image) > 0
    error = np.angle(np.exp(1j * (fitted.numpy() - phase)))[:, inside]
    assert np.abs(error).max() < 1e-3


def test_a_template_is_scaled_onto_the_image_by_its_least_squares_complex_factor():
    from pulserver.recon.handlers.epi import matched_template

    image = torch.from_numpy(_phantom())
    factor = 0.5 * np.exp(0.66j)

    matched = matched_template(image / factor, image)

    assert torch.allclose(matched, image, atol=1e-5)


def test_a_template_off_by_a_global_gain_and_phase_still_gives_the_shot_phases():
    """The field pair's forward planes, the SBRef's template, differ from its own image by a complex factor."""
    from bartorch.tools import shot_phase_basis as phase_basis

    from pulserver.recon.handlers.epi import fit_shot_phases, matched_template

    phase = _shot_phase()
    image, maps, kspace, masks = _segmented(phase)
    reference = torch.from_numpy(image) * (0.5 * np.exp(0.66j))
    start = torch.zeros((2, *image.shape))
    inside = np.abs(image) > 0

    def error(template):
        fitted = fit_shot_phases(
            kspace, maps, masks, template, start, phase_basis(image.shape, 3)
        )
        return np.abs(np.angle(np.exp(1j * (fitted.numpy() - phase)))[:, inside]).max()

    assert error(reference) > 0.1
    assert error(matched_template(reference, torch.from_numpy(image))) < 1e-3


def test_the_default_phase_basis_fits_a_local_shot_phase_that_degree_three_misses():
    """A blob of phase a fifth of the object wide: the frame-to-frame shot phase of breathing below the head."""
    from bartorch.tools import shot_phase_basis as phase_basis

    from pulserver.recon.handlers.epi import SHOT_PHASE_ORDER, fit_shot_phases

    shape = (1, 48, 48)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    blob = 0.4 * np.exp(-((x - 4) ** 2 + (y + 3) ** 2) / (2 * 5.0**2))
    phase = np.stack([np.zeros(shape), 0.5 + 0.6 * x / 48 + blob]).astype(np.float32)
    image, maps, kspace, masks = _segmented(phase)
    inside = np.abs(image) > 0

    def error(order):
        fitted = fit_shot_phases(
            kspace,
            maps,
            masks,
            torch.from_numpy(image),
            torch.zeros((2, *shape)),
            phase_basis(shape, order),
        )
        return np.abs(np.angle(np.exp(1j * (fitted.numpy() - phase)))[1][inside]).mean()

    assert error(SHOT_PHASE_ORDER) < 0.02
    assert error(3) > 0.03


def test_a_segmented_unit_is_unaliased_by_the_joint_solve_with_its_shot_phases(
    device,
):
    from pulserver.recon.handlers.epi import cg_sense

    phase = _shot_phase()
    image, maps, kspace, masks = _segmented(phase)
    sampled = masks.any(dim=0)[..., None].expand(kspace.shape[1:])
    shots = (masks, torch.exp(1j * torch.from_numpy(phase)).to(torch.complex64))

    joint = cg_sense(kspace, maps, sampled, 30, device, shots=shots)
    merged = cg_sense(kspace, maps, sampled, 30, device)

    assert _magnitude_error(joint, np.abs(image)) < 0.02
    assert _magnitude_error(merged, np.abs(image)) > 0.2


@pytest.mark.parametrize("reference", [True, False], ids=["reference", "search"])
def test_the_shot_phases_of_a_segmented_unit_are_fitted_with_or_without_a_reference(
    device, reference, caplog
):
    import logging

    from pulserver.recon.handlers.epi import EpiRecon

    phase = _shot_phase(constant=2.5)
    image, maps, kspace, masks = _segmented(phase)
    plugin = EpiRecon(0.0)
    held = torch.from_numpy(image) if reference else None

    with caplog.at_level(logging.INFO, logger="pulserver.recon"):
        solved = plugin._solved(
            kspace, maps, SimpleNamespace(device=device), held, shots=masks
        )

    assert _magnitude_error(solved, np.abs(image)) < 0.03
    assert any(
        "shot phases of a unit of 2 shots kept" in r.getMessage()
        for r in caplog.records
    )


def test_every_template_is_tried_and_the_least_residual_kept(device, caplog):
    import logging

    from pulserver.recon.handlers.epi import EpiRecon

    phase = _shot_phase(constant=2.5)
    image, maps, kspace, masks = _segmented(phase)
    noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(0))
    templates = [
        ("noise", noise.to(torch.complex64)),
        ("the object", torch.from_numpy(image)),
    ]
    plugin = EpiRecon(0.0)

    with caplog.at_level(logging.INFO, logger="pulserver.recon"):
        solved = plugin._solved(
            kspace,
            maps,
            SimpleNamespace(device=device),
            None,
            shots=masks,
            templates=templates,
        )

    messages = [r.getMessage() for r in caplog.records]
    assert _magnitude_error(solved, np.abs(image)) < 0.03
    assert any("fitted against noise:" in m for m in messages)
    assert any("fitted against the object:" in m for m in messages)
    assert not any("constant shot phases" in m for m in messages)


def test_the_shot_phases_are_removed_from_each_coil_of_a_fully_sampled_unit():
    from pulserver.recon.handlers.epi import shot_corrected

    phase = _shot_phase()
    image, maps, kspace, masks = _segmented(phase, shots=2)
    flat = _kspace(image, maps.numpy())

    corrected = shot_corrected(
        kspace, masks, torch.exp(1j * torch.from_numpy(phase)).to(torch.complex64)
    )

    error = (corrected - flat).norm() / flat.norm()
    assert float(error) < 1e-3
    assert float((kspace - flat).norm() / flat.norm()) > 0.2


def test_a_segmented_unit_whose_shots_agree_is_solved_as_one(device, caplog):
    import logging

    from pulserver.recon.handlers.epi import EpiRecon, sense_combined

    _, maps, kspace, masks = _segmented()
    plugin = EpiRecon(0.0)

    with caplog.at_level(logging.INFO, logger="pulserver.recon"):
        solved = plugin._solved(
            kspace, maps, SimpleNamespace(device=device), None, shots=masks
        )

    np.testing.assert_allclose(
        solved.cpu().numpy(), sense_combined(kspace, maps).cpu().numpy()
    )
    assert not any("shot phases" in r.getMessage() for r in caplog.records)


def test_the_shot_masks_take_each_line_to_its_segment_and_a_single_segment_none():
    from pulserver.recon.handlers.epi import shot_masks

    def header(line, segment):
        return SimpleNamespace(
            idx=SimpleNamespace(kspace_encode_step_1=line, segment=segment)
        )

    def buffer(headers):
        return SimpleNamespace(
            axes=("coil", "phase_encode", "readout"),
            headers=headers,
            position=lambda h: (h.idx.kspace_encode_step_1,),
        )

    lines = [header(line, (line // 2) % 2) for line in range(0, 16, 2)]
    masks = shot_masks(buffer(lines), (1, 16, 16))

    assert masks.shape == (2, 1, 16)
    assert masks[0, 0].nonzero().flatten().tolist() == [0, 4, 8, 12]
    assert masks[1, 0].nonzero().flatten().tolist() == [2, 6, 10, 14]
    assert shot_masks(buffer([header(4, 1), header(8, 1)]), (1, 16, 16)) is None


def test_the_shot_phase_fit_is_the_same_whichever_number_of_basis_terms_it_carries_at_once(
    monkeypatch,
):
    from bartorch.tools import shot_phase_basis as phase_basis

    from pulserver.recon.handlers import epi
    from pulserver.recon.handlers.epi import fit_shot_phases

    shape = (2, 32, 32)
    phase = _shot_phase(shape)
    image, maps, kspace, masks = _segmented(phase, shape=shape)
    reference = torch.from_numpy(image)
    start = torch.zeros((2, *shape))
    basis = phase_basis(shape, 3)

    fitted = {}
    for terms in (1, 7, basis.shape[0]):
        monkeypatch.setattr(epi, "SHOT_PHASE_TERMS_AT_ONCE", terms)
        fitted[terms] = fit_shot_phases(kspace, maps, masks, reference, start, basis)

    for terms in (1, 7):
        assert torch.allclose(fitted[terms], fitted[basis.shape[0]], atol=1e-5)


def test_a_wavelet_solve_starts_from_start_iterations_conjugate_gradient_steps(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    shape = (4, 32, 32)
    image = np.ones(shape, dtype=np.complex64)
    maps = torch.from_numpy(_maps(shape, coils=4))
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, ::3] = True
    kspace = _kspace(image, maps.numpy()) * sampled
    steps = []
    solve = epi.cg_sense

    def counted(*args, **kwargs):
        steps.append(args[3])
        return solve(*args, **kwargs)

    monkeypatch.setattr(epi, "cg_sense", counted)
    plugin = epi.EpiRecon(0.003, 40, start_iterations=7)

    plugin._solved(kspace, maps, SimpleNamespace(device=None))

    assert steps == [7]


@pytest.mark.parametrize(
    ("partitions", "expected"),
    [
        (4, ["EPI_SLAB_START_ITERATIONS", "EPI_SLAB_ITERATIONS"]),
        (1, ["EPI_ITERATIONS", "EPI_ITERATIONS"]),
    ],
)
def test_a_slab_takes_the_slab_steps_and_a_slice_the_epi_steps(
    monkeypatch, partitions, expected
):
    from pulserver.recon.handlers import epi

    shape = (partitions, 32, 32)
    maps = torch.from_numpy(_maps(shape, coils=4))
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, ::3] = True
    kspace = _kspace(np.ones(shape, dtype=np.complex64), maps.numpy()) * sampled
    steps = []
    monkeypatch.setattr(epi, "EPI_SLAB_ITERATIONS", 9)
    monkeypatch.setattr(epi, "EPI_SLAB_START_ITERATIONS", 5)
    monkeypatch.setattr(epi, "EPI_ITERATIONS", 7)
    cg, pics = epi.cg_sense, epi.pics_image

    def counted_cg(*args, **kwargs):
        steps.append(args[3])
        return cg(*args, **kwargs)

    def counted_pics(*args, **kwargs):
        steps.append(args[4])
        return pics(*args, **kwargs)

    monkeypatch.setattr(epi, "cg_sense", counted_cg)
    monkeypatch.setattr(epi, "pics_image", counted_pics)

    epi.EpiRecon(0.003)._solved(kspace, maps, SimpleNamespace(device=None))

    assert steps == [getattr(epi, name) for name in expected]


def _nodding_slab(shape=(8, 32, 32), coils=8, voxel=(2e-3, 2e-3, 2e-3)):
    from bartorch import tools

    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = np.exp(-((y / 10.0) ** 2 + (x / 9.0) ** 2 + (z / 3.0) ** 2) * 2)
    image = image + 0.5 * np.exp(-(((y - 4) / 3.0) ** 2 + ((x + 5) / 3.0) ** 2) * 2)
    image = torch.from_numpy(image.astype(np.complex64))
    maps = torch.from_numpy(_maps(shape, coils)) * torch.exp(
        1j * torch.linspace(0, 1, shape[0])
    )[None, :, None, None].to(torch.complex64)
    maps = maps / maps.abs().square().sum(0, keepdim=True).sqrt()
    masks = torch.zeros(2, *shape[:2], dtype=torch.bool)
    masks[0, :, 0::4], masks[1, :, 2::4] = True, True
    half = 0.04 / 2
    turn = torch.tensor(
        [[1, 0, 0], [0, np.cos(half), -np.sin(half)], [0, np.sin(half), np.cos(half)]],
        dtype=torch.float64,
    )
    rotations = torch.stack([torch.eye(3, dtype=torch.float64), turn @ turn])
    shifts = torch.tensor([[0, 0, 0], [0, 0.6e-3, -0.8e-3]], dtype=torch.float64)
    kspace = tools.shot_sense(maps, masks, voxel).posed(rotations, shifts)(image)
    return kspace, maps, masks, image, voxel


@pytest.fixture(scope="module")
def nodding_slab_solved():
    """The nodding slab's object, its solve at rest, its solve in the fitted shot poses, and those poses."""
    from pulserver.recon.handlers import epi

    kspace, maps, masks, image, voxel = _nodding_slab()
    context = SimpleNamespace(device=None)
    still = epi.EpiRecon(0.0, 20)._solved(kspace, maps, context)
    recon = epi.EpiRecon(0.0, 20)
    posed = recon._solved(kspace, maps, context, motion=(masks, voxel))
    return image, still, posed, recon.shot_poses


def test_a_slab_whose_second_shot_nodded_is_solved_closer_to_the_object_with_its_shot_poses(
    nodding_slab_solved,
):
    image, still, posed, _ = nodding_slab_solved

    def error(solved):
        return float((solved - image).norm() / image.norm())

    assert error(posed) < 0.5 * error(still)


def test_the_shift_of_a_nodded_slab_shot_is_recovered_to_a_twentieth_of_a_voxel(
    nodding_slab_solved,
):
    _, shifts = nodding_slab_solved[3]

    assert abs(float(shifts[1, 2]) + 0.8e-3) < 0.1e-3


@pytest.mark.parametrize("fill", ["constrained", "margosian", "pocs", "zero"])
def test_every_partial_fourier_fill_leaves_an_image_without_a_constraint_as_it_is(
    monkeypatch, fill
):
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "PARTIAL_FOURIER_FILL", fill)
    image = torch.ones((1, 8, 8), dtype=torch.complex64)
    sampled = torch.ones((1, 8, 8), dtype=torch.bool)

    assert epi._partial_fourier_filled(image, None, sampled) is image


def test_the_data_residual_of_the_object_in_its_poses_is_round_off_and_of_no_image_one():
    from bartorch import tools

    from pulserver.recon.handlers import epi

    kspace, maps, masks, image, voxel = _nodding_slab()
    half = 0.04 / 2
    turn = torch.tensor(
        [[1, 0, 0], [0, np.cos(half), -np.sin(half)], [0, np.sin(half), np.cos(half)]],
        dtype=torch.float64,
    )
    rotations = torch.stack([torch.eye(3, dtype=torch.float64), turn @ turn])
    shifts = torch.tensor([[0, 0, 0], [0, 0.6e-3, -0.8e-3]], dtype=torch.float64)
    sampled = masks.any(0)[..., None].expand(kspace.shape[1:])
    posed = (masks, voxel, rotations, shifts, tools.shot_sense(maps, masks, voxel))

    assert epi.data_residual(kspace, maps, sampled, image, None, posed) < 1e-2
    assert epi.data_residual(kspace, maps, sampled, 0 * image, None, posed) == 1.0


def test_a_slab_whose_solve_in_its_poses_fits_worse_than_no_image_is_solved_at_rest(
    monkeypatch, caplog
):
    """A posed solve that diverged (here scaled by 1e14) is dropped for the solve at rest, and the poses with it."""
    from pulserver.recon.handlers import epi

    kspace, maps, masks, _image, voxel = _nodding_slab()
    context = SimpleNamespace(device=None)
    still = epi.EpiRecon(0.0, 20)._solved(kspace, maps, context)
    cg = epi.cg_sense

    def diverged(*args, **kwargs):
        solved = cg(*args, **kwargs)
        return solved * 1e14 if kwargs.get("motion") is not None else solved

    monkeypatch.setattr(epi, "cg_sense", diverged)
    recon = epi.EpiRecon(0.0, 20)
    with caplog.at_level("WARNING"):
        solved = recon._solved(kspace, maps, context, motion=(masks, voxel))

    assert recon.shot_poses is None
    assert "no better than no image" in caplog.text
    assert float((solved - still).norm() / still.norm()) < 1e-4


def test_a_slab_whose_wavelet_solve_in_its_poses_fits_worse_than_no_image_is_solved_at_rest(
    monkeypatch, caplog
):
    """A wavelet solve in the fitted poses that diverged (here scaled by 1e14) is replaced by the slab solved at rest."""
    from pulserver.recon.handlers import epi

    kspace, maps, masks, _image, voxel = _nodding_slab()
    kspace = kspace.clone()
    kspace[:, :, : kspace.shape[2] // 4] = 0  # partial Fourier: the wavelet solve runs
    context = SimpleNamespace(device=None)
    still = epi.EpiRecon(0.003, 20)._solved(kspace, maps, context)
    pics = epi.pics_image

    def diverged(*args, **kwargs):
        solved = pics(*args, **kwargs)
        return solved * 1e14 if kwargs.get("motion") is not None else solved

    monkeypatch.setattr(epi, "pics_image", diverged)
    recon = epi.EpiRecon(0.003, 20)
    with caplog.at_level("WARNING"):
        solved = recon._solved(kspace, maps, context, motion=(masks, voxel))

    assert recon.shot_poses is None
    assert "with the wavelet prior" in caplog.text
    assert float((solved - still).norm() / still.norm()) < 1e-4


def test_a_posed_slab_solves_from_zero_in_the_slab_steps(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    kspace, maps, masks, _image, voxel = _nodding_slab()
    monkeypatch.setattr(epi, "EPI_SLAB_ITERATIONS", 9)
    monkeypatch.setattr(epi, "EPI_SLAB_START_ITERATIONS", 5)
    calls = []
    cg, pics = epi.cg_sense, epi.pics_image

    def counted_cg(*args, **kwargs):
        calls.append((args[3], kwargs.get("x0")))
        return cg(*args, **kwargs)

    def counted_pics(*args, **kwargs):
        calls.append((args[4], None))
        return pics(*args, **kwargs)

    monkeypatch.setattr(epi, "cg_sense", counted_cg)
    monkeypatch.setattr(epi, "pics_image", counted_pics)

    epi.EpiRecon(0.003)._solved(
        kspace, maps, SimpleNamespace(device=None), motion=(masks, voxel)
    )

    assert [steps for steps, _ in calls] == [5, 5, 9]
    assert calls[0][1] is None and calls[1][1] is None


def test_a_stated_iteration_count_holds_for_a_posed_slab(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    kspace, maps, masks, _image, voxel = _nodding_slab()
    steps = []
    cg = epi.cg_sense

    def counted(*args, **kwargs):
        steps.append(args[3])
        return cg(*args, **kwargs)

    monkeypatch.setattr(epi, "cg_sense", counted)

    epi.EpiRecon(0.0, 11)._solved(
        kspace,
        maps,
        SimpleNamespace(device=None),
        motion=(masks, voxel),
    )

    assert steps == [11, 11]


def test_conjugate_gradients_started_from_the_object_stay_at_it(device):
    from pulserver.recon.handlers.epi import cg_sense

    image, maps = _phantom(), _maps(coils=8)
    sampled = torch.zeros(1, 16, 16, dtype=torch.bool)
    sampled[:, ::2] = True
    kspace = _kspace(image, maps) * sampled
    maps = torch.from_numpy(maps)

    def error(solved):
        return np.linalg.norm(solved.numpy() - image) / np.linalg.norm(image)

    from_zero = cg_sense(kspace, maps, sampled, 1, device)
    from_object = cg_sense(kspace, maps, sampled, 1, device, x0=torch.from_numpy(image))

    assert error(from_object) < 1e-3
    assert error(from_object) < 0.01 * error(from_zero)


def _posed(rotations, shifts):
    kspace, maps, masks, image, voxel = _nodding_slab()
    sampled = masks.any(0)[..., None].expand(kspace.shape[1:])
    return kspace, maps, sampled, image, (masks, voxel, rotations, shifts)


def _turned(degrees):
    angle = np.radians(degrees)
    turn = torch.tensor(
        [
            [1, 0, 0],
            [0, np.cos(angle), -np.sin(angle)],
            [0, np.sin(angle), np.cos(angle)],
        ],
        dtype=torch.float64,
    )
    return torch.stack([torch.eye(3, dtype=torch.float64), turn])


def test_the_eigenvalue_of_a_slab_in_its_poses_is_kept_until_a_shot_moves_past_the_tolerance(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    still = torch.zeros(2, 3, dtype=torch.float64)
    kspace, maps, sampled, _image, motion = _posed(_turned(0.0), still)
    estimated = []
    pics_eigen = epi.pics_eigen

    def counted(*args, **kwargs):
        estimated.append(pics_eigen(*args, **kwargs))
        return estimated[-1]

    monkeypatch.setattr(epi, "pics_eigen", counted)
    recon = epi.EpiRecon(1e-3)
    context = SimpleNamespace(device=None)
    masks, voxel = motion[:2]

    def eigen(rotations, shifts, maps=maps):
        return recon._posed_eigen(
            kspace, maps, sampled, context, None, (masks, voxel, rotations, shifts)
        )

    first = eigen(_turned(0.0), still)
    assert first > 0 and len(estimated) == 1
    nudged = still.clone()
    nudged[1, 1] = 0.5 * epi.POSED_EIGEN_SHIFT
    assert eigen(_turned(0.5 * epi.POSED_EIGEN_TURN), nudged) == first
    assert len(estimated) == 1
    nudged[1, 1] = 2 * epi.POSED_EIGEN_SHIFT
    eigen(_turned(0.0), nudged)
    eigen(_turned(2 * epi.POSED_EIGEN_TURN), nudged)
    eigen(_turned(2 * epi.POSED_EIGEN_TURN), nudged, 2 * maps)
    assert len(estimated) == 4


def test_a_posed_wavelet_solve_stepped_by_its_normals_eigenvalue_reaches_the_object_as_the_fixed_step_does():
    from pulserver.recon.handlers import epi

    still = torch.zeros(2, 3, dtype=torch.float64)
    kspace, maps, sampled, image, motion = _posed(_turned(0.0), still)
    eigen = epi.pics_eigen(kspace, maps, sampled, None, motion=motion)

    def error(**kwargs):
        solved = epi.pics_image(
            kspace, maps, sampled, 1e-4, 30, None, motion=motion, **kwargs
        )
        return float((solved - image).norm() / image.norm())

    assert error(eigen=eigen) <= 1.05 * error()


def test_a_partial_fourier_slab_in_its_shot_poses_is_filled_by_pocs_after_one_wavelet_solve(
    monkeypatch,
):
    from bartorch import tools

    from pulserver.recon.handlers import epi

    _kspace_full, maps, masks, image, voxel = _nodding_slab()
    shape = tuple(image.shape)
    _z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    phased = image * torch.from_numpy(
        np.exp(1j * (0.5 * np.pi * x / 32 - 0.3 * np.pi * y / 32)).astype(np.complex64)
    )
    masks = masks.clone()
    masks[:, :, : shape[1] // 4] = False
    still = (
        torch.stack([torch.eye(3, dtype=torch.float64)] * 2),
        torch.zeros(2, 3, dtype=torch.float64),
    )
    kspace = tools.rigid_encoding(maps, masks, voxel, *still)(phased)
    solves = []
    pics = epi.pics_image

    def counted(*args, **kwargs):
        solves.append(kwargs.get("phase") is not None)
        return pics(*args, **kwargs)

    monkeypatch.setattr(epi, "pics_image", counted)
    context = SimpleNamespace(device=None)
    errors = {}
    for solve in (False, True):
        monkeypatch.setattr(epi, "PARTIAL_FOURIER_CONSTRAINED_SOLVE", solve)
        solves.clear()
        solved = epi.EpiRecon(1e-4, 30)._solved(
            kspace, maps, context, motion=(masks, voxel)
        )
        assert solves == ([True, False] if solve else [False])
        errors[solve] = float((solved.abs() - image.abs()).norm() / image.abs().norm())

    assert errors[False] < 0.015 and errors[True] < 0.015


def _shear_slab(monkeypatch):
    from bartorch import tools

    from pulserver.recon.handlers import pics

    monkeypatch.setattr(pics, "POSED_ENCODING", "shear")
    kspace, maps, masks, image, voxel = _nodding_slab()
    half = 0.04 / 2
    turn = torch.tensor(
        [[1, 0, 0], [0, np.cos(half), -np.sin(half)], [0, np.sin(half), np.cos(half)]],
        dtype=torch.float64,
    )
    rotations = torch.stack([torch.eye(3, dtype=torch.float64), turn @ turn])
    shifts = torch.tensor([[0, 0, 0], [0, 0.6e-3, -0.8e-3]], dtype=torch.float64)
    base = tools.shot_sense(maps, masks, voxel)
    kspace = base.posed(rotations, shifts)(image)
    sampled = masks.any(0)[..., None].expand(kspace.shape[1:])
    return (
        kspace,
        maps,
        masks,
        image,
        voxel,
        sampled,
        (masks, voxel, rotations, shifts, base),
    )


def test_the_object_in_its_poses_fits_a_slab_read_inside_fixed_coils_under_the_shear_encoding(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    kspace, maps, _masks, image, _voxel, sampled, posed = _shear_slab(monkeypatch)

    assert epi.data_residual(kspace, maps, sampled, image, None, posed) < 1e-4
    assert epi.data_residual(kspace, maps, sampled, image, None, posed[:4]) > 1e-3


def test_the_shot_sense_base_of_a_series_is_built_once_for_every_volume(monkeypatch):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi

    _kspace, maps, masks, _image, voxel, _sampled, _posed = _shear_slab(monkeypatch)
    built = []
    base = epi.shot_sense_base

    def counted(*args):
        built.append(1)
        return base(*args)

    monkeypatch.setattr(epi, "shot_sense_base", counted)
    recon = epi.EpiRecon(1e-3)
    context = ReconContext(header=None, exam=None, device=None)

    # Every volume hands the maps over as a new tensor, as EpiRecon._maps does.
    first = recon._shot_base(context, maps.reshape(maps.shape), masks, voxel)
    second = recon._shot_base(context, maps.reshape(maps.shape), masks, voxel)
    other = recon._shot_base(context, maps * 2, masks, voxel)

    assert first is second and other is not first and len(built) == 2
    assert len(context.memos) == 2


def test_a_wavelet_solve_over_a_smooth_phase_is_the_solve_over_the_maps_times_it():
    from pulserver.recon.handlers import epi

    kspace, maps, masks, _image, voxel = _nodding_slab()
    sampled = masks.any(0)[..., None].expand(kspace.shape[1:])
    _z, y, x = np.meshgrid(
        *(np.arange(n) - n // 2 for n in kspace.shape[1:]), indexing="ij"
    )
    smooth = torch.from_numpy(np.exp(0.3j * x / 8 - 0.2j * y / 8).astype(np.complex64))
    still = torch.stack([torch.eye(3, dtype=torch.float64)] * 2)
    motion = (masks, voxel, still, torch.zeros(2, 3, dtype=torch.float64))

    by_maps = epi.pics_image(
        kspace, maps * smooth, sampled, 1e-4, 10, None, motion=motion
    )
    by_smooth = epi.pics_image(
        kspace, maps, sampled, 1e-4, 10, None, motion=motion, smooth=smooth
    )

    assert (by_maps - by_smooth).norm() < 1e-5 * by_maps.norm()


def test_the_wavelet_of_a_multiband_unit_keeps_a_change_in_one_band_out_of_the_others(
    device,
):
    from pulserver.recon.handlers.pics import pics_image

    shape = (5, 32, 32)
    _, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    disc = ((y / 12.0) ** 2 + (x / 10.0) ** 2 < 1).astype(np.complex64)
    still = disc * (1 + 0.2 * np.arange(5)[:, None, None]).astype(np.complex64)
    active = still.copy()
    active[0, 14:18, 14:18] += 0.1
    maps = _maps(shape, coils=4)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[:, ::2] = True

    def solved(image):
        coils = torch.from_numpy(maps * image[None])
        kspace = bartorch.fft(coils, (-1, -2, -3), unitary=True).reshape(coils.shape)
        return pics_image(
            kspace * sampled,
            torch.from_numpy(maps),
            sampled,
            0.03,
            100,
            device,
            planes=True,
        ).cpu()

    change = (solved(active) - solved(still)).numpy()

    assert np.abs(change[0, 14:18, 14:18]).mean() > 0.03
    assert np.abs(change[1:, 14:18, 14:18]).max() < 1e-3


def test_a_multiband_unit_reaches_the_wavelet_solve_as_separate_band_planes(
    monkeypatch,
):
    from pulserver.recon.handlers import epi

    monkeypatch.setattr(epi, "PARTIAL_FOURIER_FILL", "margosian")
    bands, maps, calibration, volume = _caipi(3)
    plugin, context = _calibrated_plugin(calibration, kspace_filter=False)
    plugin._maps = lambda context, data, volume: torch.from_numpy(maps)
    plugin.phase_references[0] = torch.from_numpy(bands)
    unit = _band_unit(2.5)
    unit.counters = {"set": 0, "slice": 0}
    planes = []
    solve = epi.pics_image

    def recorded(*args, **kwargs):
        planes.append(kwargs.get("planes", False))
        return solve(*args, **kwargs)

    monkeypatch.setattr(epi, "pics_image", recorded)

    plugin.image(volume.numpy(), tuple(volume.shape[1:]), context, unit)

    assert planes and all(planes)


def test_a_multiband_unit_takes_its_bands_maps_and_phase_from_their_single_band_references(
    monkeypatch,
):

    bands, maps, calibration, volume = _caipi(3)
    plugin, context = _calibrated_plugin(calibration, kspace_filter=False)
    plugin._maps = lambda context, data, volume: torch.ones(
        maps.shape, dtype=torch.complex64
    )
    plugin.single_band_references = [
        (along, maps[:, band], bands[band][None])
        for band, along in enumerate((-2.5, 2.5))
    ]
    seen = []
    solve = plugin._solved

    def recorded(volume, maps, context, reference, *args, **kwargs):
        seen.append((maps, reference))
        return solve(volume, maps, context, reference, *args, **kwargs)

    monkeypatch.setattr(plugin, "_solved", recorded)
    unit = _band_unit(2.5)
    unit.counters = {"set": 0, "slice": 0}

    plugin.image(volume.numpy(), tuple(volume.shape[1:]), context, unit)

    np.testing.assert_allclose(seen[0][0].numpy(), maps)
    np.testing.assert_allclose(seen[0][1].numpy(), bands)


def test_an_sbref_is_kept_with_its_drawn_maps_at_its_position(
    monkeypatch,
):
    from pulserver.recon import ReconContext
    from pulserver.recon.handlers import epi

    y, x = np.meshgrid(*(np.arange(48) - 24,) * 2, indexing="ij")
    image = ((y / 21.0) ** 2 + (x / 17.0) ** 2 < 1).astype(np.complex64)
    steep = _steep_maps()
    smooth = torch.from_numpy(_maps((1, 48, 48), coils=8))
    monkeypatch.setattr(epi, "coil_maps", lambda context, data, estimate: smooth)
    context = ReconContext.offline()
    plugin = epi.EpiRecon(
        gradient_unwarp=False,
        intensity_correction=False,
        kspace_filter=False,
        shot_phase=False,
    )
    plugin.startup(context)
    reference = _kspace(image, steep)[:, None]

    plugin.image(
        reference.numpy(),
        (1, 48, 48),
        context,
        _reference_unit(epi.SBREF_SET),
    )

    ((along, drawn, plane),) = plugin.single_band_references
    inside = np.abs(image) > 0
    assert along == 4.0
    assert _missing(drawn, steep)[inside].max() < 1e-3
    assert plane.shape == (1, 48, 48)


def _slab_maps(shape=(8, 32, 32), coils=8):
    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    maps = np.stack(
        [
            np.exp(
                -(((y - 10 * np.cos(c)) / 14.0) ** 2)
                - ((x - 10 * np.sin(c)) / 14.0) ** 2
                - ((z - 3 * np.cos(2 * c)) / 6.0) ** 2
            )
            * np.exp(1j * c)
            for c in range(coils)
        ]
    ).astype(np.complex64)
    return maps / np.sqrt((np.abs(maps) ** 2).sum(axis=0, keepdims=True))


def test_a_slab_whose_header_states_grappa_is_filled_on_its_lattice_before_the_solve(
    device,
):
    from bartorch import fft

    from pulserver.recon.handlers import epi

    shape = (8, 32, 32)
    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = (((y / 11.0) ** 2 + (x / 9.0) ** 2 + (z / 5.0) ** 2) < 1).astype(
        np.complex64
    )
    maps = _slab_maps(shape)
    full = fft(torch.from_numpy(maps * image[None]), (-1, -2, -3), unitary=True)
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[0::2, 0::2] = True
    sampled[1::2, 1::2] = True
    plugin = epi.EpiRecon(0.0)
    plugin.unfold = "grappa"
    plugin.grappa_calibration = full[:, 1:7, 4:28, 4:28].numpy()

    filled = plugin._grappa_filled((full * sampled).to(device), sampled.to(device))

    assert len(plugin.grappa_kernels) == 1
    skipped = full * ~sampled
    assert (filled.cpu() - full).norm() < 0.1 * skipped.norm()


def test_a_host_slab_filled_by_grappa_on_the_recon_device_comes_back_on_the_host(
    device,
):
    from bartorch import fft

    from pulserver.recon.handlers import epi

    shape = (8, 32, 32)
    z, y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    image = (((y / 11.0) ** 2 + (x / 9.0) ** 2 + (z / 5.0) ** 2) < 1).astype(
        np.complex64
    )
    full = fft(
        torch.from_numpy(_slab_maps(shape) * image[None]), (-1, -2, -3), unitary=True
    )
    sampled = torch.zeros(shape, dtype=torch.bool)
    sampled[0::2, 0::2] = True
    sampled[1::2, 1::2] = True
    plugin = epi.EpiRecon(0.0)
    plugin.unfold = "grappa"
    plugin.grappa_calibration = full[:, 1:7, 4:28, 4:28].numpy()

    filled = plugin._grappa_filled(full * sampled, sampled, device)

    assert filled.device == torch.device("cpu")
    assert next(iter(plugin.grappa_kernels))[-1] == str(torch.device(device))
    assert (filled - full).norm() < 0.1 * (full * ~sampled).norm()


def test_a_multiband_unit_is_separated_by_split_slice_grappa_and_filled_in_plane(
    device, monkeypatch
):
    from types import SimpleNamespace

    from bartorch import fft

    from pulserver.recon.handlers import epi

    bands, shape = 3, (64, 48)
    y, x = np.meshgrid(*(np.arange(n) - n // 2 for n in shape), indexing="ij")
    images = np.stack(
        [
            (((y - 2 * b) / 22.0) ** 2 + ((x + b) / (16.0 + b)) ** 2 < 1)
            for b in range(bands)
        ]
    ).astype(np.complex64)
    maps = _slab_maps((bands, *shape))
    planes = fft(torch.from_numpy(maps * images[None]), (-1, -2), unitary=True)
    full = fft(planes, (1,), unitary=True)
    sampled = torch.zeros((bands, *shape), dtype=torch.bool)
    for line in range(0, shape[0], 2):
        sampled[(line // 2) % bands, line] = True
    positions = [-10.0, 0.0, 10.0]
    monkeypatch.setattr(epi, "plane_positions", lambda *args: positions)
    plugin = epi.EpiRecon(0.0)
    plugin.unfold = "grappa"
    plugin.slice_calibrations = [
        (0, p, np.pad(planes[:, b, 20:44].numpy(), ((0, 0), (20, 20), (0, 0))))
        for b, p in enumerate(positions)
    ]
    acquired = torch.zeros(shape, dtype=torch.bool)
    acquired[0::2] = True
    plugin.single_band_kspace = [
        (epi.SBREF_SET, p, (planes[:, b] * acquired).numpy())
        for b, p in enumerate(positions)
    ]
    data = SimpleNamespace(
        data=SimpleNamespace(reference=None, space=None), counters={"set": 0}
    )

    filled = plugin._planes_grappa_filled(full * sampled, data, True, device)

    assert filled.device == torch.device("cpu")
    assert (filled - full).norm() < 0.25 * (full * ~sampled).norm()
