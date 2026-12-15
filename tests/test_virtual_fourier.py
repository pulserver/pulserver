"""The virtual scanner's Fourier engine: its timeline, its event streams, and what it acquires."""

import dataclasses
import itertools
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pypulseqpp as pp
import pytest
import torch
from _analytic import trajectory
from _virtual import OFFSET, ORIENTATIONS
from bartorch import linop
from pypulseqpp import sequences
from pypulseqpp.sequences.preparation.fatsat import FAT_SHIFT_PPM

from pulserver import ir, virtual
from pulserver.virtual import _fourier
from pulserver.virtual._fourier import FourierPlayer
from pulserver.virtual._motion import _rotation, subject_motion
from pulserver.virtual._timeline import Timeline
from pulserver.virtual._tissue import Tissue, transmitted

FIXTURES = Path(__file__).parent / "fixtures" / "sequences"
#: Converged Bloch simulations of the cases below, the readouts of each joined
#: in play order: isochromats four to a voxel, at the centres of the cells
#: filling it, played block by block through the Bloch equation.
BLOCH = Path(__file__).parent / "fixtures" / "bloch"
SEQUENCES = [
    "dedup_gre_pair.seq",
    "epi_2d_main.seq",
    "gre_2d_3sl.seq",
    "mprage_stack_of_spirals_3d.seq",
    "zte_3d.seq",
]
SYSTEM = pp.Opts(B0=3.0)
#: Steps, in m, between the sheets a slab phantom stacks through its slices:
#: fine enough that the Bloch simulation dephases the orders a spoiler winds.
SHEETS = 2e-5
#: Relative residuals at which the engine agrees with the Bloch simulation on a
#: phantom filling its slices: the interleaved 12 degree slices, fat included;
#: and the 70 degree EPI, whose fat saturation the Bloch simulation spoils only
#: as finely as its
#: isochromats sample the spoiler, on water, the excitation's phase across the
#: slice beyond an ideal rotation's.
AGREEMENT = {"gre_2d_3sl.seq": (True, 0.05), "epi_2d_main.seq": (False, 0.08)}


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    """Each fixture beside the cache it converts to, at the magnet's field."""
    directory = tmp_path_factory.mktemp("fixtures")
    shutil.copytree(FIXTURES, directory, dirs_exist_ok=True)
    for name in SEQUENCES:
        ir.convert(directory / name, SYSTEM)
    return directory


def _slab(half_thickness=8e-3, radius=0.02, fat=True):
    """A water disk, and a fat disk beside it, as sheets stacked through ``half_thickness`` either side of the isocentre."""
    sheets = np.arange(-half_thickness, half_thickness + 0.5 * SHEETS, SHEETS)
    weight = SHEETS / 1e-3
    disks = []
    for z in sheets:
        disks.append(
            virtual.Ellipse(
                (0.0, 0.0, z), (radius, radius), t1=1.0, t2=0.1, intensity=weight
            )
        )
        if not fat:
            continue
        disks.append(
            virtual.Ellipse(
                (0.035, 0.0, z),
                (0.008, 0.008),
                t1=0.35,
                t2=0.07,
                shift_ppm=FAT_SHIFT_PPM,
                intensity=weight,
            )
        )
    return virtual.Phantom(disks)


@pytest.mark.parametrize("rotation", ORIENTATIONS.values(), ids=ORIENTATIONS.keys())
@pytest.mark.parametrize("name", SEQUENCES)
def test_the_timeline_samples_where_the_cache_plays_its_trajectory(
    name, rotation, converted, device
):
    timeline = Timeline(converted / name, rotation=rotation, device=device)
    _, k, _ = timeline.kspace(0, len(timeline.readouts))
    played = np.concatenate(trajectory(converted / name, rotation=rotation), 1)
    excited = np.isfinite(k).all(axis=1)

    assert k.shape == (played.shape[1], 3)
    turned = k[excited] @ rotation.T
    assert np.abs(turned - played.T[excited]).max() < 1e-6 * np.abs(played).max()
    assert np.isnan(played.T[~excited]).all() or not (~excited).any()


def test_a_readouts_echo_is_its_sample_nearest_the_centre_of_k_space(converted):
    timeline = Timeline(converted / "gre_2d_3sl.seq")
    readouts = timeline.readouts
    _, k, _ = timeline.kspace(0, len(readouts))
    for at in range(len(readouts)):
        window = np.linalg.norm(k[readouts.first[at] : readouts.first[at + 1]], axis=1)
        assert readouts.echo[at] == int(np.argmin(window))


def test_a_spoiled_train_shifts_the_states_after_each_readout_and_nowhere_else(
    converted,
):
    timeline = Timeline(converted / "gre_2d_3sl.seq")
    events = _fourier._events(timeline)
    voxel = _fourier._voxel(
        timeline,
        _fourier._Entries.from_tissue(
            _slab().tissue(4e-3, field_t=3.0), timeline.device
        ),
        4e-3,
    )
    shifted = _fourier._shifted(timeline, events, voxel, np.eye(3))

    after_readout = events.kind[:-1] == 2
    assert (shifted[after_readout] == 1).all()
    pulse_to_readout = (events.kind[:-1] == 1) & (events.kind[1:] == 2)
    assert not shifted[pulse_to_readout].any()


def test_a_flat_phantom_is_not_dephased_along_the_axis_it_does_not_span(converted):
    timeline = Timeline(converted / "gre_2d_3sl.seq")
    flat = virtual.Phantom([virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02))]).tissue(
        2e-3, field_t=3.0
    )
    entries = _fourier._Entries.from_tissue(flat, timeline.device)
    voxel = _fourier._voxel(timeline, entries, flat.spacing)

    spanned = _fourier._spanned(entries, flat.axes, timeline.rotation, voxel)

    np.testing.assert_array_equal(np.diag(spanned), [1.0, 1.0, 0.0])


def test_each_slice_is_a_station_of_its_own_readouts(converted):
    timeline = Timeline(converted / "gre_2d_3sl.seq")
    selector_of, _ = _fourier._selectors(timeline.pulses)

    stations, station_of = _fourier._stations(timeline, selector_of)

    assert len(stations) == 3
    assert (np.bincount(station_of[station_of >= 0]) > 0).sum() == 3


@pytest.mark.parametrize("carrier", [0.0, -440.0])
def test_pulses_off_centre_under_more_gradients_than_select_share_a_selector(carrier):
    # A ZTE-like shell: a pulse per spoke, its frequency following its
    # gradient to a centre off the isocentre, over a common carrier.
    rng = np.random.default_rng(0)
    directions = rng.normal(size=(200, 3))
    gradient = 1e5 * directions / np.linalg.norm(directions, axis=1, keepdims=True)
    offset = gradient @ np.array([0.025, -0.01, 0.005]) + carrier
    detuning = np.linspace(-5e4, 5e4, 17)
    pulses = SimpleNamespace(
        gradient=gradient,
        band=np.column_stack([detuning[0] + offset, detuning[-1] + offset]),
        profiles=((detuning, np.ones_like(detuning)),),
        profile=np.zeros(len(offset), dtype=np.int64),
        direction=np.zeros((len(offset), 3)),
        trace=np.full(len(offset), -1),
    )

    _, selectors = _fourier._selectors(pulses)

    assert selectors.size == 1
    step = (detuning[1] - detuning[0]) / 16.0
    np.testing.assert_allclose(_fourier._offsets(pulses), carrier, atol=step / 2)


def test_a_zte_off_centre_acquires_what_one_at_the_isocentre_does_of_the_object_moved_back(
    converted, tmp_path
):
    # Off centre every spoke's pulse follows the precession at the centre in
    # phase; played in the isocentre's frame, an unspoiled ZTE lost its signal.
    shutil.copy(FIXTURES / "zte_3d.seq", tmp_path / "zte_3d.seq")
    ir.convert(tmp_path / "zte_3d.seq", SYSTEM, fov_offset=OFFSET)

    def disks(centre):
        return virtual.Phantom(
            [
                virtual.Ellipse((centre[0], centre[1], z), (0.03, 0.03))
                for z in np.arange(-0.03, 0.0301, 0.004)
            ]
        ).tissue(4e-3, field_t=3.0)

    shifted = np.stack(
        virtual.simulate(
            tmp_path / "zte_3d.seq", disks(np.zeros(3)), centre=OFFSET, device="cpu"
        )
    )
    centred = np.stack(
        virtual.simulate(converted / "zte_3d.seq", disks(-OFFSET), device="cpu")
    )

    assert np.linalg.norm(shifted - centred) < 0.05 * np.linalg.norm(centred)


def test_a_pulse_played_without_a_gradient_selects_by_frequency(converted):
    timeline = Timeline(converted / "epi_2d_main.seq")
    pulses = timeline.pulses
    saturation = pulses.use == 4
    water = virtual.Phantom([virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02))])
    fat = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02), shift_ppm=FAT_SHIFT_PPM)]
    )
    _, selectors = _fourier._selectors(pulses)
    column = np.flatnonzero(selectors == np.flatnonzero(saturation)[0])

    flips = {
        name: _fourier._profiles(
            _fourier._Entries.from_tissue(
                phantom.tissue(2e-3, field_t=3.0), timeline.device
            ),
            selectors,
            pulses,
        )[:, column]
        for name, phantom in (("water", water), ("fat", fat))
    }

    assert not pulses.gradient[saturation].any()
    assert (flips["water"] == 0).all()
    assert (flips["fat"] > 0).all()


def test_a_spectral_spatial_pulse_selects_by_frequency_and_by_position_along_its_slab(
    tmp_path,
):
    path = tmp_path / "spsp.seq"
    slab = 0.04
    main = sequences.epi3D_sequence(
        n_x=32, n_y=16, n_z=8, fov_z=slab, n_dummy=0, excitation="spsp"
    )[-1]
    sequences.write(path, main)
    ir.convert(path, SYSTEM)
    pulses = Timeline(path).pulses
    excitation = pulses.use == 1
    _, selectors = _fourier._selectors(pulses)
    column = np.flatnonzero(selectors == np.flatnonzero(excitation)[0])

    def flip(z, shift_ppm=0.0):
        phantom = virtual.Phantom(
            [virtual.Ellipse((0.0, 0.0, z), (0.02, 0.02), shift_ppm=shift_ppm)]
        )
        entries = _fourier._Entries.from_tissue(
            phantom.tissue(2e-3, field_t=3.0), "cpu"
        )
        levels = _fourier._profiles(entries, selectors, pulses)[:, column]
        return _fourier._LEVELS[levels.long().cpu().numpy()].mean()

    assert (pulses.trace[excitation] >= 0).all()
    np.testing.assert_allclose(
        np.abs(pulses.direction[excitation]), [[0, 0, 1]] * excitation.sum(), atol=1e-6
    )
    assert flip(0.0) == pytest.approx(1.0, abs=0.05)
    assert flip(0.0, FAT_SHIFT_PPM) < 0.05
    assert flip(slab) == 0.0
    trace = pulses.traces[pulses.trace[excitation][0]]
    assert trace.width == pytest.approx(slab, rel=0.25)


@pytest.mark.parametrize("name", AGREEMENT)
def test_the_fourier_engine_acquires_what_a_bloch_simulation_does_of_a_phantom_filling_its_slices(
    name, converted, device
):
    fat, agreement = AGREEMENT[name]
    phantom = _slab(fat=fat)
    sequence = converted / name
    player = FourierPlayer(sequence, phantom.tissue(3e-3, field_t=3.0), device=device)
    fourier = np.concatenate(
        [readout.ravel() for readout in player.readouts(0, player.blocks)]
    )
    bloch = np.load(BLOCH / f"{Path(name).stem}.npy")

    assert fourier.shape == bloch.shape
    assert np.linalg.norm(fourier - bloch) < agreement * np.linalg.norm(bloch)


@pytest.mark.parametrize(
    ("gradient", "spacing", "warned"),
    [(True, 4e-3, True), (False, 4e-3, False), (True, 0.5e-3, False)],
)
def test_a_field_sampled_no_finer_than_the_encoded_voxel_is_warned_of(
    gradient, spacing, warned, caplog
):
    tissue = SimpleNamespace(
        spacing=spacing,
        frequency=np.array([0.0, 50.0]) if gradient else np.array([10.0, 10.0]),
    )
    reach = np.array([0.5 / 1e-3, 0.5 / 1e-3, 0.0])  # 1 mm in plane

    with caplog.at_level("WARNING", logger="pulserver.virtual"):
        assert _fourier._warn_if_coarse(tissue, reach) is warned

    assert ("sample the tissue finer" in caplog.text) is warned


def test_a_scan_on_a_tissue_plays_through_the_fourier_engine(converted):
    sequence = converted / "gre_2d_3sl.seq"
    tissue = _slab(half_thickness=2e-3).tissue(4e-3, field_t=3.0)

    chunks = list(virtual.Scan(sequence, tissue).chunks(0.1, sound=False))

    readouts = [readout for chunk in chunks for readout in chunk.readouts]
    assert len(readouts) == len(Timeline(sequence).readouts)
    assert all(readout.dtype == np.complex64 for readout in readouts)
    assert chunks[-1].stop == pytest.approx(virtual.Scan(sequence, tissue).duration)


def _steady(kind, path, *, selective, lines=16, dummies=64, matrix=32, fov=0.12):
    """A 2D SSFP whose repetitions wind one z crusher: after the readout ("fid"), before it ("echo") or between two ("dess")."""
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0
    )
    seq = pp.Sequence(system)
    flip = np.radians(30.0)
    if selective:
        rf, gz, rephaser = pp.make_sinc_pulse(
            flip,
            duration=2e-3,
            slice_thickness=5e-3,
            time_bw_product=4,
            system=system,
            return_gz=True,
        )
    else:
        rf, gz = pp.make_block_pulse(flip, duration=2e-4, system=system), None
        rephaser = pp.make_trapezoid("z", area=1e-3, duration=4e-4, system=system)
    read = pp.make_trapezoid(
        "x", flat_area=matrix / fov, flat_time=1.6e-3, system=system
    )
    adc = pp.make_adc(
        matrix, duration=read.flat_time, delay=read.rise_time, system=system
    )
    prephaser = pp.make_trapezoid("x", area=-read.area / 2, system=system)
    crusher = pp.make_trapezoid("z", area=4.0 / 5e-3, system=system)
    span = pp.calc_duration(prephaser)

    def readout(area, acquiring):
        encode = pp.make_trapezoid("y", area=area, duration=span, system=system)
        rewind = pp.make_trapezoid("y", area=-area, duration=span, system=system)
        seq.add_block(prephaser, encode)
        seq.add_block(read, adc) if acquiring else seq.add_block(read)
        seq.add_block(prephaser, rewind)

    for at in range(dummies + lines):
        area = (max(at - dummies, lines // 2) - lines // 2) / fov
        seq.add_block(rf, gz) if gz is not None else seq.add_block(rf)
        seq.add_block(rephaser)
        if kind == "echo":
            seq.add_block(crusher)
        readout(area, at >= dummies)
        if kind == "dess":
            seq.add_block(crusher)
            readout(area, at >= dummies)
        if kind == "fid":
            seq.add_block(crusher)
        seq.add_block(pp.make_trapezoid("z", area=rephaser.area, system=system))
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


@pytest.mark.parametrize(
    "kind, pathways", [("fid", {0}), ("echo", {1}), ("dess", {0, 1})]
)
def test_each_readout_reads_the_pathway_that_passes_the_centre_during_it(
    kind, pathways, tmp_path
):
    sequence = _steady(kind, tmp_path / f"{kind}.seq", selective=True)

    assert set(Timeline(sequence).readouts.pathway.tolist()) == pathways


@pytest.mark.parametrize(
    "kind, selective, offset_hz",
    [
        ("fid", False, 0.0),
        ("echo", False, 0.0),
        ("dess", False, 0.0),
        ("echo", True, 0.0),
        ("echo", False, 30.0),
        ("dess", False, 30.0),
    ],
)
def test_the_fourier_engine_acquires_what_a_bloch_simulation_does_of_an_unspoiled_steady_state(
    kind, selective, offset_hz, tmp_path, device
):
    sequence = _steady(kind, tmp_path / f"{kind}.seq", selective=selective)
    water = _slab(half_thickness=6e-3, radius=0.03, fat=False)
    player = FourierPlayer(
        sequence,
        water.tissue(2e-3, field_t=3.0, off_resonance_hz=offset_hz),
        device=device,
    )
    fourier = np.concatenate(
        [readout.ravel() for readout in player.readouts(0, player.blocks)]
    )
    profile = "selective" if selective else "hard"
    bloch = np.load(BLOCH / f"steady_{kind}_{profile}_{int(offset_hz)}hz.npy")

    assert np.linalg.norm(fourier - bloch) < 0.05 * np.linalg.norm(bloch)


def _balanced(path, *, matrix=32, fov=0.12, lines=32, dummies=200):
    """A 2D bSSFP: hard pulses alternating in phase, every gradient of a repetition balanced."""
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0
    )
    seq = pp.Sequence(system)
    rf = pp.make_block_pulse(np.radians(40.0), duration=2e-4, system=system)
    read = pp.make_trapezoid(
        "x", flat_area=matrix / fov, flat_time=1.6e-3, system=system
    )
    adc = pp.make_adc(
        matrix, duration=read.flat_time, delay=read.rise_time, system=system
    )
    prephaser = pp.make_trapezoid("x", area=-read.area / 2, system=system)
    span = pp.calc_duration(prephaser)
    for at in range(dummies + lines):
        rf.phase_offset = adc.phase_offset = np.pi * (at % 2)
        area = (at - dummies - lines // 2) / fov if at >= dummies else 0.0
        seq.add_block(rf)
        seq.add_block(
            prephaser, pp.make_trapezoid("y", area=area, duration=span, system=system)
        )
        seq.add_block(read, adc) if at >= dummies else seq.add_block(read)
        seq.add_block(
            prephaser, pp.make_trapezoid("y", area=-area, duration=span, system=system)
        )
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


def test_a_balanced_steady_state_reads_the_free_induction_as_a_bloch_simulation_does(
    tmp_path, device
):
    sequence = _balanced(tmp_path / "bssfp.seq")
    water = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.03, 0.03), t1=0.8, t2=0.08)]
    )
    player = FourierPlayer(sequence, water.tissue(2e-3, field_t=3.0), device=device)
    fourier = np.concatenate(
        [readout.ravel() for readout in player.readouts(0, player.blocks)]
    )
    bloch = np.load(BLOCH / "bssfp.npy")

    assert not np.any(player._timeline.readouts.pathway)
    assert np.linalg.norm(fourier - bloch) < 0.05 * np.linalg.norm(bloch)


def test_a_stream_plays_its_repetitions_until_they_settle_and_reads_the_rest_off_the_last(
    tmp_path, device, monkeypatch
):
    sequence = _steady("fid", tmp_path / "fid.seq", selective=False)
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.03, 0.03), t1=0.01, t2=0.005)]
    ).tissue(2e-3, field_t=3.0)
    periodic = _fourier._periodic
    counts = {}

    def counted(stream, settle_us):
        played, column = periodic(stream, settle_us)
        counts.update(events=stream.kind.size, played=played.kind.size)
        return played, column

    def acquired():
        player = FourierPlayer(sequence, tissue, device=device)
        return np.concatenate(
            [readout.ravel() for readout in player.readouts(0, player.blocks)]
        )

    monkeypatch.setattr(_fourier, "_periodic", counted)
    settled = acquired()
    monkeypatch.setattr(
        _fourier,
        "_periodic",
        lambda stream, settle_us: (
            stream,
            np.arange(np.count_nonzero(stream.kind == 2)),
        ),
    )
    whole = acquired()

    assert counts["played"] < counts["events"] / 2
    assert np.linalg.norm(settled - whole) < 1e-3 * np.linalg.norm(whole)


def test_finer_than_its_cubes_a_scan_reads_their_spectrum_off_the_lattice_they_lie_on(
    tmp_path, device
):
    sequence = _steady("fid", tmp_path / "fid.seq", selective=False, matrix=96)
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.01, -0.005, 0.0), (0.03, 0.02), t1=0.8, t2=0.08)],
        coils=4,
    ).tissue(2e-3, field_t=3.0)
    player = FourierPlayer(sequence, tissue, device=device)
    grid = player._grids[0]
    k = player._timeline.kspace(0, len(player._timeline.readouts))[1]
    k = k[np.isfinite(k).all(axis=1)][::7]

    at = torch.as_tensor(k, device=device)
    spectrum = grid.spectrum(at).cpu().numpy()
    traj = grid.trajectory(at).to(torch.float32)
    held = grid.sensitivity(grid.sensitivities, 1, 2) * grid.images[:1]
    read = linop.NUFFT(traj[None], (1, *grid.shape), toeplitz=False)(held)
    read = read.reshape(-1).cpu().numpy() * np.sqrt(grid.points) * spectrum
    read *= np.exp(-2j * np.pi * (k @ grid.centre))
    cells = torch.nonzero(held[0] != 0)
    position = np.tile(grid.centre, (cells.shape[0], 1))
    for at, axis in enumerate(grid.axes):
        index = cells[:, held.dim() - 2 - at].cpu().numpy()
        position[:, axis] += (index - grid.size[at] // 2) * grid.delta[at]
    values = held[0][tuple(cells.T)].cpu().numpy()
    summed = np.exp(-2j * np.pi * k @ position.T) @ values * spectrum

    assert grid.lattice == 2e-3
    assert np.linalg.norm(read - summed) < 1e-2 * np.linalg.norm(summed)


def test_a_scan_read_span_by_span_reads_what_it_reads_whole(
    tmp_path, device, monkeypatch
):
    monkeypatch.setattr(_fourier, "_SPAN_SAMPLES", 64)
    monkeypatch.setattr(_fourier, "_AHEAD_SAMPLES", 512)
    sequence = _steady("fid", tmp_path / "fid.seq", selective=False)
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.03, 0.03), t1=0.8, t2=0.08)], coils=2
    ).tissue(2e-3, field_t=3.0)
    player = FourierPlayer(sequence, tissue, device=device)
    spans, first = [], 0
    while first < player.blocks:
        last = player.boundary(first + 1)
        spans.extend(player.readouts(first, last))
        first = last
    whole = list(
        FourierPlayer(sequence, tissue, device=device).readouts(0, player.blocks)
    )

    assert len(spans) == len(whole) > 2
    scale = max(np.abs(readout).max() for readout in whole)
    for span, readout in zip(spans, whole, strict=True):
        np.testing.assert_allclose(span, readout, rtol=0, atol=1e-5 * scale)


def test_a_scan_acquired_in_batches_under_a_small_budget_reads_what_it_reads_whole(
    tmp_path, device, monkeypatch
):
    sequence = _steady("fid", tmp_path / "fid.seq", selective=False)
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.03, 0.03), t1=0.8, t2=0.08)], coils=2
    ).tissue(2e-3, field_t=3.0)
    reference = FourierPlayer(sequence, tissue, device=device)
    whole = list(reference.readouts(0, reference.blocks))
    monkeypatch.setattr(_fourier, "_BUDGET", 1 << 12)
    player = FourierPlayer(sequence, tissue, device=device)
    batched = list(player.readouts(0, player.blocks))

    assert len(batched) == len(whole) > 2
    scale = max(np.abs(readout).max() for readout in whole)
    for part, readout in zip(batched, whole, strict=True):
        np.testing.assert_allclose(part, readout, rtol=0, atol=1e-5 * scale)


def test_a_3d_image_sampled_only_on_its_kz_zero_plane_transforms_as_in_3d(device):
    from bartorch import linop

    generator = torch.Generator().manual_seed(0)
    images = torch.randn(3, 6, 8, 10, dtype=torch.complex64, generator=generator)
    planar = torch.zeros(1, 50, 3)
    planar[..., :2] = (torch.rand(1, 50, 2, generator=generator) - 0.5) * 8
    tilted = planar.clone()
    tilted[..., 2] = 1e-6
    images, planar, tilted = images.to(device), planar.to(device), tilted.to(device)

    flat = _fourier._transform(planar, tuple(images.shape))(images)
    whole = linop.NUFFT(tilted, tuple(images.shape), toeplitz=False)(images)

    np.testing.assert_allclose(
        flat.reshape(3, -1).cpu().numpy(),
        whole.reshape(3, -1).cpu().numpy(),
        rtol=0,
        atol=1e-2 * float(whole.abs().max()),
    )


def test_a_direction_holding_a_fraction_of_a_percent_of_many_equal_rows_is_kept(device):
    generator = torch.Generator().manual_seed(0)
    common, rare = torch.linalg.qr(
        torch.randn(1344, 2, dtype=torch.complex64, generator=generator)
    ).Q.T
    rows = 16384
    values = torch.cat([common.expand(rows, -1), rare[None] * (0.003 * rows) ** 0.5])

    _, kept = _fourier._leading(values.to(device), 1e-2)

    assert kept.shape[0] == 2


def test_the_temporal_basis_spans_a_class_holding_most_magnetization_among_many_small_ones(
    device,
):
    generator = torch.Generator().manual_seed(0)
    shared, own = torch.linalg.qr(
        torch.randn(64, 2, dtype=torch.complex64, generator=generator)
    ).Q.T
    many = 20000
    signals = torch.cat([shared.expand(many, -1), (shared + 0.3 * own)[None]])
    carried = torch.cat([torch.ones(many), torch.tensor([float(many)])])
    player = SimpleNamespace(_tolerance=1e-2)

    rows = _fourier.FourierPlayer._spanning(
        player, signals[None].to(device), carried.to(device), 64
    )

    bulk = signals[-1:].to(device)
    left = bulk - (bulk @ rows.mH) @ rows
    assert float(left.norm() / bulk.norm()) <= 1e-2


def test_a_rare_group_of_flip_angles_joins_the_nearest_one_the_same_pulses_turn(
    device,
):
    groups = torch.tensor(
        [[5, 20], [5, 21], [5, 23], [0, 20]], dtype=torch.int8, device=device
    )
    group_of = torch.tensor([0] * 9000 + [1] * 995 + [2] * 4 + [3], device=device)
    density = torch.ones(group_of.numel(), device=device)

    kept, joined = _fourier._merged(groups, group_of, density)

    assert kept.cpu().tolist() == [[5, 20], [5, 21], [0, 20]]
    assert torch.equal(
        kept[joined], groups[torch.tensor([0] * 9000 + [1] * 999 + [3], device=device)]
    )


#: A system whose pulses and readouts start after their dead times.
DIFFUSION_SYSTEM = pp.Opts(
    max_grad=40,
    grad_unit="mT/m",
    max_slew=150,
    slew_unit="T/m/s",
    rf_ringdown_time=20e-6,
    rf_dead_time=100e-6,
    adc_dead_time=10e-6,
    B0=3.0,
)


def _spin_echo(directory, amplitude_hz_per_m):
    """A spin echo with a trapezoid lobe either side of its refocusing pulse, read at the echo; the lobe, and the block between each lobe's start and the next lobe's."""
    system = DIFFUSION_SYSTEM
    lobe = pp.make_trapezoid(
        "x",
        amplitude=amplitude_hz_per_m,
        flat_time=10e-3,
        rise_time=0.3e-3,
        system=system,
    )
    weighting = (
        [lobe] if amplitude_hz_per_m else [pp.make_delay(pp.calc_duration(lobe))]
    )
    seq = pp.Sequence(system)
    seq.add_block(
        pp.make_block_pulse(np.pi / 2, duration=0.5e-3, delay=100e-6, system=system)
    )
    seq.add_block(*weighting)
    seq.add_block(pp.make_delay(2e-3))
    seq.add_block(
        pp.make_block_pulse(
            np.pi, duration=0.5e-3, delay=100e-6, use="refocusing", system=system
        )
    )
    seq.add_block(pp.make_delay(2e-3))
    seq.add_block(*weighting)
    seq.add_block(pp.make_adc(1, duration=20e-6, delay=10e-6, system=system))
    path = directory / f"spin_echo_{amplitude_hz_per_m:.0f}.seq"
    seq.write(str(path))
    ir.convert(path, system)
    return path, lobe


def test_a_readouts_b_value_is_stejskal_and_tanners_of_the_lobes_either_side_of_its_refocusing_pulse(
    tmp_path,
):
    amplitude = 30e-3 * DIFFUSION_SYSTEM.gamma
    path, lobe = _spin_echo(tmp_path, amplitude)
    timeline = Timeline(path)
    rise, width = lobe.rise_time, lobe.flat_time + lobe.rise_time
    separation = 1e-6 * (timeline.starts_us[5] - timeline.starts_us[1])
    expected = (2.0 * np.pi * amplitude) ** 2 * (
        width**2 * (separation - width / 3.0) + rise**3 / 30.0 - width * rise**2 / 6.0
    )

    np.testing.assert_allclose(timeline.readout_b_values(), [expected], rtol=1e-9)


def test_a_diffusing_tissue_loses_exp_minus_b_d_of_its_echo_to_the_lobes(tmp_path):
    diffusion = 3e-9
    phantom = virtual.Phantom(
        [virtual.Ellipse((0, 0, 0), (0.05, 0.05), t1=1.0, t2=0.1, diffusion=diffusion)]
    )
    echoes = []
    for amplitude in (0.0, 30e-3 * DIFFUSION_SYSTEM.gamma):
        path, _ = _spin_echo(tmp_path, amplitude)
        (readout,) = virtual.simulate(path, phantom.tissue(2e-3), device="cpu")
        echoes.append(np.abs(readout).max())
    b = Timeline(path).readout_b_values()[0]

    assert echoes[1] / echoes[0] == pytest.approx(np.exp(-b * diffusion), rel=1e-4)


def test_a_tissue_that_does_not_diffuse_takes_no_b_values(tmp_path, monkeypatch):
    path, _ = _spin_echo(tmp_path, 30e-3 * DIFFUSION_SYSTEM.gamma)
    monkeypatch.setattr(
        Timeline, "readout_b_values", lambda self: pytest.fail("b-values taken")
    )
    phantom = virtual.Phantom(
        [virtual.Ellipse((0, 0, 0), (0.05, 0.05), t1=1.0, t2=0.1)]
    )

    virtual.simulate(path, phantom.tissue(2e-3), device="cpu")


def test_a_subject_held_in_a_pose_acquires_what_a_phantom_placed_in_it_does(
    converted,
):
    ellipses = [
        virtual.Ellipse((0.01, 0.0, 0.0), (0.05, 0.03), t1=1.0, t2=0.1),
        virtual.Ellipse(
            (0.02, 0.01, 0.0), (0.01, 0.01), t1=0.5, t2=0.05, intensity=0.5
        ),
    ]
    angle, shift = 0.2, (0.004, -0.003, 0.0)
    turn = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    path = converted / "gre_2d_3sl.seq"

    placed = virtual.simulate(
        path,
        virtual.Phantom(ellipses, rotation=turn, position=shift).tissue(1e-3),
        device="cpu",
    )
    held = virtual.simulate(
        path,
        virtual.Phantom(ellipses).tissue(1e-3),
        device="cpu",
        motion=virtual.RigidMotion(lambda t: turn, lambda t: shift),
    )

    placed, held = np.concatenate(placed, axis=1), np.concatenate(held, axis=1)
    assert np.linalg.norm(held - placed) < 1e-2 * np.linalg.norm(placed)


#: Waves, in 1/m, of four receive coils fixed in the physical frame: 0.1 m
#: long in the plane of the slices, at four angles, and 0.05 m along z.
_WAVES = (
    np.stack(
        [
            np.cos(np.pi / 2 * np.arange(4)),
            np.sin(np.pi / 2 * np.arange(4)),
            np.full(4, 2.0),
        ]
    )
    / 0.1
)

#: An object posed in the tests of coils that stay in place.
_POSED = [
    virtual.Ellipse((0.01, 0.0, 0.0), (0.05, 0.03), t1=1.0, t2=0.1),
    virtual.Ellipse((0.02, 0.01, 0.0), (0.01, 0.01), t1=0.5, t2=0.05, intensity=0.5),
]


def _fixed_coils(points: np.ndarray) -> np.ndarray:
    """Return four coils' sensitivities, ``1 + cos(2 pi q . r) / 2`` for each of :data:`_WAVES`, at ``(n, 3)`` physical points."""
    return 1.0 + 0.5 * np.cos(2.0 * np.pi * (np.asarray(points) @ _WAVES))


def _received_by(tissue, receive):
    """Return ``tissue`` received by four coils of sensitivities ``receive``."""
    return dataclasses.replace(tissue, receive=receive, coils=4)


@pytest.mark.parametrize(
    ("vector", "shift"),
    [
        ((0.0, 0.0, 0.0), (0.004, -0.003, 0.0)),
        ((0.0, 0.0, 0.2), (0.004, -0.003, 0.0)),
        ((0.1, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ],
    ids=["translated", "turned", "tilted"],
)
def test_a_moved_subject_is_received_by_coils_that_stay_in_place(
    converted, vector, shift
):
    turn = _rotation(np.array(vector))
    path = converted / "gre_2d_3sl.seq"

    def acquired(tissue, motion=None):
        readouts = virtual.simulate(path, tissue, device="cpu", motion=motion)
        return np.concatenate(readouts, axis=1)

    placed = virtual.Phantom(_POSED, rotation=turn, position=shift).tissue(1e-3)
    fixed = acquired(_received_by(placed, _fixed_coils))
    carried = acquired(
        _received_by(placed, lambda p: _fixed_coils((np.asarray(p) - shift) @ turn))
    )
    held = acquired(
        _received_by(virtual.Phantom(_POSED).tissue(1e-3), _fixed_coils),
        virtual.RigidMotion(lambda t: turn, lambda t: shift),
    )

    apart = np.linalg.norm(fixed - carried)
    assert apart > 3e-2 * np.linalg.norm(fixed)
    assert np.linalg.norm(held - fixed) < 1e-2 * np.linalg.norm(fixed)
    assert np.linalg.norm(held - carried) == pytest.approx(apart, rel=0.1)


def test_a_subject_held_still_is_received_as_one_without_motion(converted):
    path = converted / "gre_2d_3sl.seq"
    tissue = _received_by(virtual.Phantom(_POSED).tissue(1e-3), _fixed_coils)

    still = np.concatenate(virtual.simulate(path, tissue, device="cpu"), axis=1)
    held = np.concatenate(
        virtual.simulate(path, tissue, device="cpu", motion=virtual.RigidMotion()),
        axis=1,
    )

    assert np.linalg.norm(held - still) <= 1e-6 * np.linalg.norm(still)


def test_readouts_whose_poses_round_to_the_same_steps_share_one_set_of_coils():
    turn, shift = _fourier._COIL_TURN, _fourier._COIL_SHIFT
    turns = np.stack(
        [_rotation(np.array([0.0, 0.0, a])) for a in (0.0, 0.4 * turn, 1.6 * turn)]
    )
    shifts = np.array([[0.0, 0.0, 0.0], [0.4 * shift, 0.0, 0.0], [0.0, 0.0, 0.0]])

    held, turned, shifted = _fourier._coil_poses(turns, shifts)

    assert held[0] == held[1] != held[2]
    np.testing.assert_allclose(
        turned[held[2]], _rotation(np.array([0.0, 0.0, 2.0 * turn])), atol=1e-12
    )
    np.testing.assert_array_equal(shifted[held[1]], 0.0)


def test_a_subject_that_jumps_holds_each_pose_until_its_next_move():
    motion = virtual.RigidMotion.jumps(
        rate_hz=2.0, translation_m=1e-3, rotation_rad=0.01, duration_s=10.0, seed=3
    )
    times = np.linspace(0.0, 10.0, 2001)
    poses = [motion.transform(t) for t in times]
    moved = np.array(
        [
            not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
            for a, b in itertools.pairwise(poses)
        ]
    )

    np.testing.assert_array_equal(poses[0][0], np.eye(3))
    np.testing.assert_array_equal(poses[0][1], np.zeros(3))
    assert 5 <= moved.sum() <= 40
    for turn, _ in poses:
        np.testing.assert_allclose(turn @ turn.T, np.eye(3), atol=1e-12)


#: A motion model at rest at zero, turning about and drifting from a centre
#: off the isocentre.
_CENTRE = np.array([0.01, -0.02, 0.0])


def _turning(t):
    return _rotation(np.array([0.1 * t, 0.0, 0.05 * t]))


def _drifting(t):
    return np.array([1e-3 * t, 0.0, -2e-3 * t])


def test_a_motion_without_a_start_plays_its_model_from_the_start_of_the_scan():
    motion = virtual.RigidMotion(_turning, _drifting, _CENTRE)

    assert motion.start == 0.0
    for t in (0.0, 0.5, 7.0):
        turn, shift = motion.transform(t)
        np.testing.assert_array_equal(turn, _turning(t))
        np.testing.assert_allclose(
            shift, _CENTRE - _turning(t) @ _CENTRE + _drifting(t), atol=1e-15
        )


def test_a_motion_holds_the_subject_at_rest_before_its_start():
    motion = virtual.RigidMotion(_turning, _drifting, _CENTRE, start=2.0)

    for t in (0.0, 1.0, 2.0 - 1e-9):
        turn, shift = motion.transform(t)
        np.testing.assert_array_equal(turn, np.eye(3))
        np.testing.assert_array_equal(shift, np.zeros(3))


def test_a_motion_plays_its_model_from_its_start_continuously():
    model = virtual.RigidMotion(_turning, _drifting, _CENTRE)
    motion = virtual.RigidMotion(_turning, _drifting, _CENTRE, start=2.0)

    for t in (2.0, 2.5, 7.0):
        for moved, modelled in zip(
            motion.transform(t), model.transform(t - 2.0), strict=True
        ):
            np.testing.assert_allclose(moved, modelled, atol=1e-15)
    for rest, started in zip(
        motion.transform(2.0 - 1e-9), motion.transform(2.0), strict=True
    ):
        np.testing.assert_allclose(started, rest, atol=1e-12)


@pytest.mark.parametrize(
    "options",
    [
        SimpleNamespace(nod=(2.0, 4.0), drift=None, jumps=None),
        SimpleNamespace(nod=(2.0, 4.0), drift=(0.0, 0.0, 1.0), jumps=(0.5, 1.0, 1.0)),
    ],
    ids=["nod", "composed"],
)
def test_a_subjects_motion_from_a_start_is_its_motion_from_zero_delayed(options):
    model, motion = subject_motion(options), subject_motion(options, start=3.0)

    np.testing.assert_array_equal(motion.transform(1.0)[0], np.eye(3))
    np.testing.assert_array_equal(motion.transform(1.0)[1], np.zeros(3))
    for t in (3.0, 4.0, 9.5):
        for moved, modelled in zip(
            motion.transform(t), model.transform(t - 3.0), strict=True
        ):
            np.testing.assert_allclose(moved, modelled, atol=1e-15)


def test_a_motion_starts_at_a_time_or_at_imaging():
    with pytest.raises(ValueError, match="imaging"):
        virtual.RigidMotion(start="later")
    with pytest.raises(ValueError, match="takes its start from the sequence"):
        virtual.RigidMotion(start="imaging").transform(0.0)


def test_imaging_starts_at_the_excitation_of_the_last_files_first_readout(
    converted,
):
    timeline = Timeline(converted / "dedup_gre_pair.seq")
    readouts, played = timeline.readouts, timeline.played
    files = played["subsequence"][readouts.block]
    first = int(np.argmax(files == files.max()))
    block = readouts.block[first]
    dwell = 1e-9 * float(played["adc_dwell_ns"][block])

    start = _fourier._imaging_start(timeline)

    assert files.max() == 1
    assert timeline.starts_us[np.argmax(played["subsequence"] == 1)] <= 1e6 * start
    # The fixture's echo time, TE in its definitions, is 5 ms.
    assert 1e-6 * readouts.echo_us[first] - start == pytest.approx(5e-3, abs=dwell)


def test_a_subject_at_rest_until_imaging_moves_only_in_the_last_file(converted):
    path = converted / "dedup_gre_pair.seq"
    tissue = virtual.Phantom(_POSED).tissue(1e-3)
    timeline = Timeline(path)
    last = timeline.played["subsequence"][timeline.readouts.block] == 1

    def acquired(start=None):
        # A shift: a turn would widen the k-space, and so the grid, of the
        # readouts at rest too.
        motion = None
        if start is not None:
            motion = virtual.RigidMotion(
                offset=lambda t: [0.004, -0.003, 0.0], start=start
            )
        return virtual.simulate(path, tissue, device="cpu", motion=motion)

    def joined(readouts, chosen):
        return np.concatenate(list(itertools.compress(readouts, chosen)), axis=1)

    still = acquired()
    imaging = acquired("imaging")
    timed = acquired(_fourier._imaging_start(timeline))

    rest, moved = joined(still, ~last), joined(still, last)
    assert np.linalg.norm(joined(imaging, ~last) - rest) <= 1e-6 * np.linalg.norm(rest)
    assert np.linalg.norm(joined(imaging, last) - moved) > 1e-2 * np.linalg.norm(moved)
    given = np.concatenate(timed, axis=1)
    resolved = np.concatenate(imaging, axis=1)
    assert np.linalg.norm(resolved - given) <= 1e-4 * np.linalg.norm(given)


def test_a_delaying_girf_plays_the_moment_its_delay_later(converted):
    delay_s = 20e-6
    plain = Timeline(converted / "gre_2d_3sl.seq")
    late = Timeline(
        converted / "gre_2d_3sl.seq", girf=virtual.Girf.delay_lowpass(delay_s, 0.0)
    )
    blocks = np.flatnonzero(plain.played["adc"] != 0)[:5]
    since = np.full(blocks.size, 500.0)

    np.testing.assert_allclose(
        late.moment(blocks, since),
        plain.moment(blocks, since - 1e6 * delay_s),
        atol=1e-9,
    )


def test_a_girf_has_unit_gain_at_zero_frequency():
    girf = virtual.Girf.delay_lowpass(20e-6, 10e-6)
    np.testing.assert_allclose(girf.impulse.sum(axis=0) * girf.dt_s, 1.0, rtol=1e-12)


def test_a_readout_of_one_shape_is_spanned_by_one_finite_term():
    column = torch.ones((10, 1), dtype=torch.complex64)
    basis = _fourier._span(lambda: iter([column]), 10, 1e-3, torch.device("cpu"))
    assert basis.shape == (10, 1)
    assert torch.isfinite(basis).all()
    np.testing.assert_allclose(
        torch.abs(basis.mH @ column).item(), np.sqrt(10.0), rtol=1e-5
    )


def _free_induction(path, phase):
    """A hard pulse of phase ``phase``, in rad, and a readout of its free induction, converted beside ``path``."""
    seq = pp.Sequence(SYSTEM)
    seq.add_block(
        pp.make_block_pulse(np.pi / 8, duration=5e-4, phase_offset=phase, system=SYSTEM)
    )
    seq.add_block(pp.make_adc(num_samples=16, duration=1.6e-3, system=SYSTEM))
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


@pytest.mark.parametrize("phase", [0.5, -2.0])
def test_a_channel_driven_at_phase_phi_turns_the_signal_by_minus_phi_as_a_pulse_of_phase_phi_does(
    tmp_path, device, phase
):
    water = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.03, 0.03), t1=0.8, t2=0.08)]
    )
    tissue = water.tissue(2e-3, field_t=3.0)
    driven = SimpleNamespace(
        transmit=lambda points: np.ones((len(points), 1), complex),
        default_shim=np.array([np.exp(1j * phase)]),
    )
    shimmed = dataclasses.replace(
        tissue, transmit=transmitted(driven, tissue.positions)
    )

    def first_sample(path, tissue):
        player = FourierPlayer(path, tissue, device=device)
        return list(player.readouts(0, player.blocks))[-1].ravel()[0]

    still = first_sample(_free_induction(tmp_path / "still.seq", 0.0), tissue)
    pulsed = first_sample(_free_induction(tmp_path / "pulsed.seq", phase), tissue)
    drive = first_sample(_free_induction(tmp_path / "drive.seq", 0.0), shimmed)

    assert np.angle(pulsed / still) == pytest.approx(
        np.angle(np.exp(-1j * phase)), abs=1e-4
    )
    assert np.angle(drive / still) == pytest.approx(
        np.angle(np.exp(-1j * phase)), abs=1e-4
    )


def test_a_moment_to_the_edge_of_k_space_does_not_shift_the_states_on_either_side_of_rounding():
    edge = _fourier.SHIFT_CYCLES
    rounded = np.array([edge * (1 - 1e-12), edge, edge * (1 + 1e-12)])
    assert not _fourier._dephases(rounded).any()
    assert _fourier._dephases(np.array([1.5 * edge])).all()


def test_a_noisy_scan_is_the_noiseless_scan_plus_the_noise_of_each_readout(converted):
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02))], coils=2
    ).tissue(2e-3)
    noise = virtual.ReceiveNoise(np.array([[1.0, 0.4], [0.4, 1.0]]), std=0.1, seed=2)
    path = converted / "gre_2d_3sl.seq"

    clean = virtual.simulate(path, tissue, device="cpu")
    noisy = virtual.simulate(path, tissue, device="cpu", noise=noise)

    for at, (a, b) in enumerate(zip(clean, noisy, strict=True)):
        np.testing.assert_allclose(b - a, noise(at, a.shape[1]), atol=1e-5)


def test_a_played_inversion_turns_each_group_by_its_profile_not_as_an_ideal_inversion():
    from blochsim.sequence import EventType, RfUse

    stream = _fourier._Stream(
        kind=np.array([1, 1, 0]),
        time_us=np.array([0.0, 1000.0, 2000.0]),
        selector=np.array([0, 0, -1]),
        flip=np.array([np.pi, np.pi / 2, 0.0]),
        use=np.array([int(RfUse.INVERSION), int(RfUse.EXCITATION), 0]),
        phase=np.zeros(3),
        orders=np.zeros(3, dtype=np.int64),
        shift_us=np.zeros(3),
        readout=np.array([-1, -1, 0]),
        definition=np.zeros(3, dtype=np.int64),
    )

    description = _fourier._description(stream, np.zeros((1, 1), dtype=np.int64), "cpu")

    uses = [e.rf_use for e in description.events if e.type is EventType.RF]
    assert RfUse.INVERSION not in uses
    assert uses[1] is RfUse.EXCITATION


def _inverted_then_read(path, offset_hz):
    """A hyperbolic-secant inversion ``offset_hz`` off resonance, a spoiler, then a 90 degree hard pulse read once."""
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0
    )
    seq = pp.Sequence(system)
    if offset_hz is not None:
        inversion = pp.make_adiabatic_pulse(
            "hypsec", duration=20e-3, beta=300.0, freq_offset=offset_hz, system=system
        )
        seq.add_block(inversion)
        seq.add_block(pp.make_trapezoid("z", area=4.0 / 1e-3, system=system))
    seq.add_block(pp.make_delay(20e-3))
    seq.add_block(pp.make_block_pulse(np.pi / 2, duration=2e-4, system=system))
    seq.add_block(pp.make_adc(64, duration=3.2e-3, system=system))
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


def test_an_inversion_far_off_the_water_resonance_leaves_the_water_signal_alone(
    tmp_path,
):
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02), t1=1.0, t2=0.1)]
    ).tissue(4e-3)

    def signal(offset_hz, name):
        path = _inverted_then_read(tmp_path / name, offset_hz)
        (readout,) = virtual.simulate(path, tissue, device="cpu")
        return complex(np.asarray(readout).sum())

    plain = signal(None, "plain.seq")
    assert signal(-1500.0, "off.seq") / plain == pytest.approx(1.0, abs=0.02)
    assert (signal(0.0, "on.seq") / plain).real < -0.8


def _inverted_under(tmp_path, scale, adiabatic):
    """Signal after an inversion, over the signal without one, with the transmit field at ``scale`` of nominal."""
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02), t1=1e3, t2=0.1)]
    ).tissue(4e-3)
    weak = dataclasses.replace(
        tissue, transmit=np.full(len(tissue.positions), scale, complex)
    )
    system = pp.Opts(
        max_grad=30, grad_unit="mT/m", max_slew=120, slew_unit="T/m/s", B0=3.0
    )

    def read(name, inverted):
        seq = pp.Sequence(system)
        if inverted:
            seq.add_block(
                pp.make_adiabatic_pulse(
                    "hypsec", duration=10e-3, beta=800.0, system=system
                )
                if adiabatic
                else pp.make_block_pulse(
                    np.pi, duration=1e-3, system=system, use="inversion"
                )
            )
            seq.add_block(pp.make_trapezoid("x", area=4.0 / 1e-3, system=system))
        seq.add_block(pp.make_delay(10e-3))
        seq.add_block(pp.make_block_pulse(np.pi / 2, duration=2e-4, system=system))
        seq.add_block(pp.make_adc(64, duration=3.2e-3, system=system))
        path = tmp_path / name
        seq.write(str(path))
        ir.convert(path, SYSTEM)
        (readout,) = virtual.simulate(path, weak, device="cpu")
        return complex(np.asarray(readout).sum())

    tag = f"{'adiabatic' if adiabatic else 'hard'}-{scale}"
    return (read(f"inv-{tag}.seq", True) / read(f"plain-{tag}.seq", False)).real


def test_an_adiabatic_inversion_still_inverts_where_the_transmit_field_is_weak(
    tmp_path,
):
    assert _inverted_under(tmp_path, 0.7, adiabatic=True) < -0.9


def test_a_hard_inversion_turns_by_its_flip_times_the_transmit_field(tmp_path):
    assert _inverted_under(tmp_path, 0.7, adiabatic=False) == pytest.approx(
        np.cos(0.7 * np.pi), abs=0.03
    )


def test_a_constant_physiological_field_shifts_the_readouts_as_a_frequency_offset_of_the_object_does(
    tmp_path,
):
    system = pp.Opts(B0=3.0)
    seq = pp.Sequence(system)
    seq.add_block(pp.make_block_pulse(np.pi / 6, duration=2e-4, system=system))
    seq.add_block(pp.make_adc(64, duration=6.4e-3, system=system))
    path = tmp_path / "fid.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    ppm = 0.2

    def disk(shift_ppm):
        return virtual.Phantom(
            [
                virtual.Ellipse(
                    (0.0, 0.0, 0.0), (0.02, 0.02), t1=1.0, t2=0.1, shift_ppm=shift_ppm
                )
            ]
        ).tissue(4e-3, field_t=3.0)

    shifted = virtual.simulate(path, disk(ppm), device="cpu")
    offset_hz = ppm * 1e-6 * SYSTEM.gamma * SYSTEM.B0
    steady = virtual.PhysiologicalField([offset_hz], [1e9], phases_rad=[np.pi / 2])
    moved = virtual.simulate(path, disk(0.0), device="cpu", physiology=steady)

    for a, b in zip(shifted, moved, strict=True):
        np.testing.assert_allclose(b, a, atol=2e-3 * np.abs(a).max())


def test_a_spin_echo_refocuses_a_constant_physiological_field_as_it_refocuses_a_frequency_offset(
    tmp_path,
):
    system = pp.Opts(B0=3.0)
    seq = pp.Sequence(system)
    seq.add_block(pp.make_block_pulse(np.pi / 2, duration=2e-4, system=system))
    seq.add_block(pp.make_delay(10e-3))
    seq.add_block(
        pp.make_block_pulse(np.pi, duration=2e-4, use="refocusing", system=system)
    )
    seq.add_block(pp.make_delay(6.8e-3))
    seq.add_block(pp.make_adc(64, duration=6.4e-3, system=system))
    path = tmp_path / "se.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    ppm = 0.2

    def disk(shift_ppm):
        return virtual.Phantom(
            [
                virtual.Ellipse(
                    (0.0, 0.0, 0.0), (0.02, 0.02), t1=1.0, t2=0.1, shift_ppm=shift_ppm
                )
            ]
        ).tissue(4e-3, field_t=3.0)

    shifted = virtual.simulate(path, disk(ppm), device="cpu")
    offset_hz = ppm * 1e-6 * SYSTEM.gamma * SYSTEM.B0
    steady = virtual.PhysiologicalField([offset_hz], [1e9], phases_rad=[np.pi / 2])
    moved = virtual.simulate(path, disk(0.0), device="cpu", physiology=steady)

    for a, b in zip(shifted, moved, strict=True):
        np.testing.assert_allclose(b, a, atol=2e-3 * np.abs(a).max())


def test_a_physiological_field_is_the_sum_of_its_sinusoids():
    field = virtual.PhysiologicalField([2.0, 0.5], [4.0, 1.0], phases_rad=[0.0, 0.0])
    assert field(1.0) == pytest.approx(2.0)
    assert field(0.25) == pytest.approx(2.0 * np.sin(np.pi / 8) + 0.5)
    with pytest.raises(ValueError):
        virtual.PhysiologicalField([1.0], [0.0])


def _multiband_epi(path):
    """A two-slice multiband 2D EPI, CAIPI blips along z, written to ``path`` and converted."""
    main = sequences.epi2D_sequence(
        n_x=32, n_y=16, n_slices=2, multiband=2, n_dummy=0, slice_spacing=8e-3
    )[-1]
    sequences.write(path, main)
    ir.convert(path, SYSTEM)
    return path


def test_a_subject_moved_through_multiband_slices_takes_no_encoding_phase_from_the_move(
    tmp_path,
):
    path = _multiband_epi(tmp_path / "mb.seq")
    tissue = virtual.Phantom(
        [
            virtual.Ellipse((0.0, 0.0, z), (0.06, 0.04), t1=1.0, t2=0.1)
            for z in np.arange(-0.02, 0.0201, 1e-3)
        ]
    ).tissue(2e-3)
    still = np.concatenate(virtual.simulate(path, tissue, device="cpu"), axis=1)
    through = np.concatenate(
        virtual.simulate(
            path,
            tissue,
            device="cpu",
            motion=virtual.RigidMotion(offset=lambda t: [0.0, 0.0, 2e-3]),
        ),
        axis=1,
    )
    within = np.concatenate(
        virtual.simulate(
            path,
            tissue,
            device="cpu",
            motion=virtual.RigidMotion(offset=lambda t: [1e-2, 0.0, 0.0]),
        ),
        axis=1,
    )

    assert np.linalg.norm(through - still) < 1e-3 * np.linalg.norm(still)
    assert np.linalg.norm(within - still) > 0.1 * np.linalg.norm(still)


def test_a_subject_moved_along_z_in_a_non_selective_3d_scan_keeps_its_encoding_phase(
    converted,
):
    path = converted / "zte_3d.seq"
    tissue = virtual.Phantom(
        [virtual.Ellipse((0.0, 0.0, 0.0), (0.05, 0.04), t1=1.0, t2=0.1)]
    ).tissue(2e-3)
    still = np.concatenate(virtual.simulate(path, tissue, device="cpu"), axis=1)
    moved = np.concatenate(
        virtual.simulate(
            path,
            tissue,
            device="cpu",
            motion=virtual.RigidMotion(offset=lambda t: [0.0, 0.0, 1e-2]),
        ),
        axis=1,
    )

    assert np.linalg.norm(moved - still) > 0.1 * np.linalg.norm(still)


def test_a_subject_moved_through_its_slices_is_excited_where_it_lies_at_the_pulse(
    tmp_path,
):
    path = _multiband_epi(tmp_path / "mb.seq")
    tissue = virtual.Phantom(
        [
            virtual.Ellipse((0.0, 0.0, z), (0.06, 0.04), t1=1.0, t2=0.1)
            for z in np.arange(1e-3, 0.0201, 1e-3)
        ]
    ).tissue(2e-3)

    def energy(offset_m):
        motion = virtual.RigidMotion(offset=lambda t: [0.0, 0.0, offset_m])
        readouts = virtual.simulate(path, tissue, device="cpu", motion=motion)
        return np.linalg.norm(np.concatenate(readouts, axis=1))

    still = energy(0.0)
    assert energy(1.2e-2) < 0.05 * still
    assert energy(-1.2e-2) > 1.5 * still


def test_a_subject_moved_out_of_a_spectral_spatial_slab_is_no_longer_excited(
    tmp_path,
):
    system = pp.Opts(
        max_grad=80, grad_unit="mT/m", max_slew=200, slew_unit="T/m/s", B0=7.0
    )
    main = sequences.epi3D_sequence(
        system,
        n_x=16,
        n_y=16,
        n_z=8,
        fov_x=0.2,
        fov_y=0.2,
        fov_z=0.04,
        n_dummy=0,
        excitation="spsp",
        field_pair=False,
    )[-1]
    path = tmp_path / "spsp.seq"
    sequences.write(path, main)
    ir.convert(path, system)
    tissue = virtual.Phantom(
        [
            virtual.Ellipse((0.0, 0.0, z), (0.07, 0.05), t1=1.0, t2=0.05)
            for z in np.arange(-0.016, 0.0161, 2e-3)
        ]
    ).tissue(4e-3)

    def energy(offset_m):
        motion = virtual.RigidMotion(offset=lambda t: [0.0, 0.0, offset_m])
        readouts = virtual.simulate(path, tissue, device="cpu", motion=motion)
        return np.linalg.norm(np.concatenate(readouts, axis=1))

    assert energy(0.08) < 0.05 * energy(0.0)


def test_readouts_transformed_one_image_term_at_a_time_match_those_transformed_at_once(
    tmp_path, monkeypatch
):
    from pulserver.virtual import _fourier

    path = _multiband_epi(tmp_path / "mb.seq")
    tissue = virtual.Phantom(
        [
            virtual.Ellipse(
                (0.0, 0.0, z), (0.06, 0.04), t1=1.0, t2=0.1, shift_ppm=0.5 * (z > 0)
            )
            for z in np.arange(-0.02, 0.0201, 1e-3)
        ]
        + [virtual.Ellipse((0.02, 0.0, 0.0), (0.02, 0.01), t1=0.3, t2=0.03)]
    ).tissue(2e-3, field_t=3.0)
    motion = virtual.RigidMotion(offset=lambda t: [0.0, 0.0, 2e-3 * t])
    player = _fourier.FourierPlayer(path, tissue, device="cpu", motion=motion)
    assert max(grid.images.shape[0] for grid in player._grids if grid) > 1
    at_once = player._acquired(0, player._timeline.readouts.first.size - 1)
    monkeypatch.setattr(_fourier, "_BUDGET", 1)
    one_by_one = player._acquired(0, player._timeline.readouts.first.size - 1)

    np.testing.assert_allclose(
        one_by_one, at_once, rtol=1e-4, atol=1e-6 * np.abs(at_once).max()
    )


def test_a_multiband_pulses_profile_reaches_bands_farther_than_64_over_its_duration(
    tmp_path,
):
    system = pp.Opts(
        max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s", B0=7.0
    )
    duration = 3e-3
    excitation = sequences.SmsExcitation(
        system,
        60.0,
        thickness_m=2e-3,
        slice_gap_m=40e-3,
        n_bands=3,
        duration_s=duration,
    )
    seq = pp.Sequence(system)
    seq.add_block(excitation.rf, excitation.gz)
    seq.add_block(pp.make_adc(64, duration=3.2e-3, system=system))
    path = tmp_path / "multiband.seq"
    seq.write(str(path))
    ir.convert(path, SYSTEM)

    detuning, ratio = Timeline(path).pulses.profiles[0]
    bands = np.asarray(excitation.band_positions_m) * excitation.gz.amplitude

    assert np.abs(bands).max() * duration > 64.0
    for band in bands:
        assert ratio[np.argmin(np.abs(detuning - band))] > 0.5


def test_an_inversion_recovery_with_one_dummy_nulls_a_long_t2_tissue_as_a_short_t2_one(
    tmp_path,
):
    """Transverse magnetization a dummy excitation leaves is not refocused by the next inversion.

    The fixture is pypulseqpp's ``epi2D_sequence`` over 4 interleaved slices
    with an inversion (TR 1.3 s, TI 0.58 s, one dummy cycle, 24 x 24 matrix).
    Its dummy excitation saturates a slice before its first inversion; the
    transverse magnetization it leaves reaches that inversion, and the moments of the slices played in between dephase that
    pathway, so the tissue sits at its null after one dummy whatever its T2.
    """
    path = tmp_path / "ir_epi_2d_4sl.seq"
    shutil.copy(Path(__file__).parent / "fixtures" / "virtual" / path.name, path)
    ir.convert(path, SYSTEM)

    def peak(t2):
        plane = virtual.Phantom(
            [virtual.Ellipse((0.0, 0.0, 0.0), (0.02, 0.02), t1=4.3, t2=t2)]
        ).tissue(2e-3)
        heights = np.arange(-16e-3, 16e-3, 0.5e-3)
        count = len(plane.positions)
        slab = dataclasses.replace(
            plane,
            positions=np.concatenate(
                [
                    np.column_stack([plane.positions[:, :2], np.full(count, z)])
                    for z in heights
                ]
            ),
            **{
                name: np.tile(getattr(plane, name), heights.size)
                for name in ("density", "t1", "t2", "t2_prime", "frequency")
            },
        )
        readouts = virtual.simulate(path, slab, device="cpu")
        return max(np.abs(np.asarray(readout)).max() for readout in readouts)

    assert peak(2.0) < 1.5 * peak(0.07)


def _hard_pulse_then_kz(path, kz):
    """A hard pulse, moments of ``kz`` (1/m) along z and 100 1/m along y, and a read along x, converted beside ``path``."""
    seq = pp.Sequence(SYSTEM)
    seq.add_block(pp.make_block_pulse(np.pi / 36, duration=5e-4, system=SYSTEM))
    seq.add_block(
        pp.make_trapezoid("z", area=kz, duration=1e-3, system=SYSTEM),
        pp.make_trapezoid("y", area=100.0, duration=1e-3, system=SYSTEM),
    )
    seq.add_block(
        pp.make_trapezoid("x", area=-8.0 / 0.064, duration=1e-3, system=SYSTEM)
    )
    read = pp.make_trapezoid(
        "x", flat_area=16.0 / 0.064, flat_time=3.2e-4, system=SYSTEM
    )
    adc = pp.make_adc(16, duration=3.2e-4, delay=read.rise_time, system=SYSTEM)
    seq.add_block(read, adc)
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


@pytest.mark.parametrize("gap", [0.016, 0.026, 0.054])
@pytest.mark.parametrize("kz", [2.6, 6.4, 20.0, 31.25])
def test_two_slices_apart_along_an_axis_read_with_a_small_moment_add_up_as_each_alone(
    tmp_path, device, kz, gap
):
    # Two discs ``gap`` apart along z, encoded along x and y, read with a
    # fraction of a cycle along z across them, as the bands of a multiband
    # group under a residual or CAIPI moment: the phase between them is kept
    # to the cycles a grid may leave off, so the signal of both is the sum of
    # each alone. The gaps keep the discs on the tissue's lattice.
    def disc(x, z):
        return virtual.Ellipse((x, 0.0, z), (3e-3, 3e-3), t1=1.5, t2=0.05)

    discs = [disc(-0.01, -gap / 2), disc(0.01, gap / 2)]
    path = _hard_pulse_then_kz(tmp_path / "kz.seq", kz)

    def read(ellipses):
        tissue = virtual.Phantom(ellipses).tissue(0.5e-3, field_t=3.0)
        player = FourierPlayer(path, tissue, device=device)
        return list(player.readouts(0, player.blocks))[-1].ravel()

    both = read(discs)
    each = read(discs[:1]) + read(discs[1:])

    dropped = np.pi * _fourier._UNENCODED_CYCLES
    assert np.linalg.norm(both - each) <= max(1e-2, dropped) * np.linalg.norm(each)


@pytest.mark.parametrize("kz", [6.4, 20.0])
def test_two_wide_slices_of_a_coarse_lattice_add_up_as_each_alone(tmp_path, device, kz):
    # Discs wide against the lattice and a trajectory that needs no grid finer
    # than it, as the bands of a 1.6 mm multiband group of a brain phantom:
    # read off the lattice, the signal of both is the sum of each alone.
    def disc(x, z):
        return virtual.Ellipse((x, 0.0, z), (0.01, 0.01), t1=1.5, t2=0.05)

    discs = [disc(-0.012, -0.013), disc(0.012, 0.013)]
    path = _hard_pulse_then_kz(tmp_path / "kz.seq", kz)

    def read(ellipses):
        tissue = virtual.Phantom(ellipses).tissue(1e-3, field_t=3.0)
        player = FourierPlayer(path, tissue, device=device)
        return list(player.readouts(0, player.blocks))[-1].ravel()

    both = read(discs)
    each = read(discs[:1]) + read(discs[1:])

    assert np.linalg.norm(both - each) <= 1e-2 * np.linalg.norm(each)


def test_a_turned_phantom_read_along_three_axes_is_warned_of(tmp_path, caplog):
    turn = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, np.cos(0.035), -np.sin(0.035)],
            [0.0, np.sin(0.035), np.cos(0.035)],
        ]
    )
    discs = [
        virtual.Ellipse((x, 0.0, z), (0.01, 0.01), t1=1.5, t2=0.05)
        for x, z in ((-0.012, -0.013), (0.012, 0.013))
    ]
    tissue = virtual.Phantom(discs, rotation=turn).tissue(1e-3, field_t=3.0)
    path = _hard_pulse_then_kz(tmp_path / "kz.seq", 20.0)
    with caplog.at_level("WARNING", logger="pulserver.virtual"):
        player = FourierPlayer(path, tissue, device="cpu")
        list(player.readouts(0, player.blocks))

    assert "do not add up exactly" in caplog.text


def test_the_same_play_of_the_same_tissue_reads_the_same_samples(tmp_path, device):
    # Two plays of one cache on one tissue are one measurement: any
    # difference between them is solver-visible noise that no scanner has.
    discs = [
        virtual.Ellipse((-0.01, 0.0, -0.013), (3e-3, 3e-3), t1=1.5, t2=0.05),
        virtual.Ellipse((0.01, 0.0, 0.013), (3e-3, 3e-3), t1=1.0, t2=0.08),
    ]
    path = _hard_pulse_then_kz(tmp_path / "kz.seq", 6.4)
    tissue = virtual.Phantom(discs).tissue(0.5e-3, field_t=7.0)

    def play():
        player = FourierPlayer(path, tissue, device=device)
        return np.concatenate(
            [np.asarray(r).ravel() for r in player.readouts(0, player.blocks)]
        )

    first, second = play(), play()
    assert np.linalg.norm(second - first) <= 1e-6 * np.linalg.norm(first)


def _thin_slice_gradient_echo(path, thickness_m, repetitions=12):
    """A spoiled single-slice gradient echo of ``thickness_m``, written to ``path`` and converted."""
    system = pp.Opts(max_grad=40, grad_unit="mT/m", max_slew=150, slew_unit="T/m/s")
    rf, gz, gz_rephase = pp.make_sinc_pulse(
        flip_angle=np.radians(60.0),
        duration=3e-3,
        slice_thickness=thickness_m,
        time_bw_product=4,
        apodization=0.5,
        system=system,
        return_gz=True,
    )
    adc = pp.make_adc(64, duration=3.2e-3, system=system)
    spoiler = pp.make_trapezoid("z", area=40.0 / thickness_m, system=system)
    seq = pp.Sequence(system)
    for _ in range(repetitions):
        seq.add_block(rf, gz)
        seq.add_block(gz_rephase)
        seq.add_block(adc)
        seq.add_block(spoiler)
        seq.add_block(pp.make_delay(20e-3))
    seq.write(str(path))
    ir.convert(path, SYSTEM)
    return path


@pytest.mark.parametrize("offset_m", [2.5e-4, 5e-4])
def test_a_slice_thinner_than_the_tissues_cubes_moved_through_uniform_tissue_keeps_its_signal(
    tmp_path, offset_m
):
    path = _thin_slice_gradient_echo(tmp_path / "thin.seq", 0.8e-3)
    grid = np.arange(-4, 5) * 1e-3
    positions = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(
        -1, 3
    )
    count = len(positions)
    tissue = Tissue(
        positions=positions,
        density=np.full(count, 1e-9),
        t1=np.full(count, 1.0),
        t2=np.full(count, 0.05),
        t2_prime=np.full(count, np.inf),
        frequency=np.zeros(count),
        spacing=1e-3,
        axes=np.eye(3),
        transmit=None,
        receive=lambda points: None,
        coils=1,
    )

    def last_echo(shift_m):
        motion = virtual.RigidMotion(offset=lambda t: [0.0, 0.0, shift_m])
        readouts = virtual.simulate(path, tissue, device="cpu", motion=motion)
        return np.abs(readouts[-1]).max()

    still = last_echo(0.0)
    assert abs(last_echo(offset_m) / still - 1.0) < 0.05
