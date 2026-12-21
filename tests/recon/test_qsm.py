"""The qsm reconstruction: the maps of the stated anatomy once the last echo is in, from each echo as pics makes it."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import calibration_header, coil_phantom
from test_pics import (
    COILS,
    MATRIX,
    UNCORRECTED,
    Images,
    contrasts_in_header,
    reconstruct,
    stream,
    vials,
)

from pulserver.recon.handlers import qsm
from pulserver.recon.handlers.pics import MAGNITUDE_SERIES
from pulserver.recon.handlers.qsm import QsmRecon

pytest.importorskip("bartorch")
torch = pytest.importorskip("torch")


class Maps(QsmRecon):
    """Records the echoes and echo times each call to ``maps`` is given, and makes no map; corrections off unless asked for."""

    def __init__(self, **kwargs):
        super().__init__(**{**UNCORRECTED, **kwargs})
        self.results = []
        self.calls = []
        self.solves = []

    def spawn(self):
        clone = super().spawn()
        clone.results, clone.calls, clone.solves = (
            self.results,
            self.calls,
            self.solves,
        )
        return clone

    def recon(self, context, branch, data):
        result = super().recon(context, branch, data)
        self.results.extend(result if isinstance(result, list) else [result])
        return result

    def maps(self, context, data, echoes, te, magnitudes=None):
        self.calls.append((echoes, te, magnitudes))
        self.solves.append((self.wavelet, self.iterations))
        return []


def magnitudes(results):
    """Return the magnitude images (series 0) among ``results``, each a result or a list of them."""
    flat = []
    for result in results:
        flat.extend(result if isinstance(result, list) else [result])
    return [
        np.asarray(result.data)
        for result in flat
        if result is not None and not result.series_index
    ]


def multi_echo(te_ms, echoes=None, lines=None):
    """Echoes ``vials`` then ``coil_phantom`` unless ``echoes`` gives the k-space of each, every line of each unless ``lines`` gives those of each."""
    if echoes is None:
        echoes = [vials(), coil_phantom(COILS, MATRIX)[2]]
    echoes = list(echoes)[: len(te_ms)]
    if lines is None:
        lines = [range(MATRIX)] * len(echoes)
    acquisitions = []
    for echo, (kspace, sampled) in enumerate(zip(echoes, lines, strict=False)):
        for acquisition in stream(kspace, sampled):
            acquisition.idx.contrast = echo
            acquisitions.append(acquisition)
    header = contrasts_in_header(len(echoes))
    header.sequenceParameters = SimpleNamespace(TE=list(te_ms))
    return echoes, acquisitions, header


def test_the_maps_follow_the_last_echo_once_and_take_each_echo_as_pics_makes_it(
    device,
):
    _, acquisitions, header = multi_echo([3.0, 8.0])
    plugin = Maps(joint_echoes=False)

    reconstruct(acquisitions, header, device=device, plugin=plugin)
    pics = Images(wavelet=qsm.PHANTOM_WAVELET, iterations=qsm.PHANTOM_ITERATIONS)
    reconstruct(acquisitions, header, device=device, plugin=pics)

    expected = magnitudes(pics.results)
    assert len(expected) == 2
    ((echoes, te, corrected),) = plugin.calls
    for result, reference in zip(corrected, expected, strict=True):
        assert result.series_index == MAGNITUDE_SERIES
        np.testing.assert_allclose(
            result.data, reference, rtol=1e-5, atol=1e-6 * reference.max()
        )
    assert echoes.shape == (2, MATRIX, MATRIX)
    assert np.iscomplexobj(echoes)
    np.testing.assert_allclose(
        np.abs(echoes), np.stack(expected), rtol=1e-5, atol=1e-6 * expected[0].max()
    )
    assert te == pytest.approx([3e-3, 8e-3])


def test_the_magnitudes_the_rss_takes_are_intensity_corrected_and_the_complex_echoes_are_not():
    pytest.importorskip("SimpleITK")
    kspace = coil_phantom(COILS, MATRIX)[2]
    _, acquisitions, header = multi_echo([3.0, 8.0], echoes=[kspace, 0.5 * kspace])
    corrected = Maps(kspace_filter=True, intensity_correction=True)
    filtered = Maps(kspace_filter=True)

    reconstruct(acquisitions, header, plugin=corrected)
    reconstruct(acquisitions, header, plugin=filtered)

    ((echoes, _, magnitudes_),) = corrected.calls
    ((reference, _, _),) = filtered.calls
    for result in magnitudes_:
        history = result.attributes["ImageProcessingHistory"]
        assert "FERMI" in history
        assert "N4" in history
    np.testing.assert_allclose(
        echoes, reference, rtol=1e-5, atol=1e-6 * np.abs(reference).max()
    )


def test_echoes_solved_together_keep_the_ratio_of_echoes_that_differ_by_a_factor(
    device,
):
    kspace = vials()
    _, acquisitions, header = multi_echo([3.0, 8.0], echoes=[kspace, 0.4 * kspace])
    plugin = Maps(joint_echoes=True)

    reconstruct(acquisitions, header, device=device, plugin=plugin)

    ((echoes, _, _),) = plugin.calls
    np.testing.assert_allclose(
        echoes[1], 0.4 * echoes[0], rtol=1e-4, atol=1e-5 * np.abs(echoes[0]).max()
    )


def test_echoes_solved_together_differ_from_echoes_solved_alone():
    _, acquisitions, header = multi_echo([3.0, 8.0])
    joint, alone = Maps(joint_echoes=True), Maps(joint_echoes=False)

    reconstruct(acquisitions, header, plugin=joint)
    reconstruct(acquisitions, header, plugin=alone)

    ((together, _, _),) = joint.calls
    ((separate, _, _),) = alone.calls
    assert together.shape == separate.shape
    assert not np.allclose(together, separate, rtol=1e-3)


def test_echoes_that_sample_different_lines_are_solved_alone():
    lines = [range(MATRIX), [line for line in range(MATRIX) if line % 4 != 1]]
    _, acquisitions, header = multi_echo([3.0, 8.0], lines=lines)
    joint, alone = Maps(joint_echoes=True), Maps(joint_echoes=False)

    reconstruct(acquisitions, header, plugin=joint)
    reconstruct(acquisitions, header, plugin=alone)

    ((together, _, _),) = joint.calls
    ((separate, _, _),) = alone.calls
    np.testing.assert_allclose(
        together, separate, rtol=1e-5, atol=1e-6 * np.abs(separate).max()
    )


def test_a_multi_echo_scan_sends_no_echo_and_the_maps_take_the_echoes_complex(
    device,
):
    _, acquisitions, header = multi_echo([3.0, 8.0])
    plugin = Maps()

    reconstruct(acquisitions, header, device=device, plugin=plugin)

    assert [r for r in plugin.results if r is not None] == []
    ((echoes, _, _),) = plugin.calls
    assert np.iscomplexobj(echoes)
    assert np.abs(np.angle(echoes)).max() > 0.1


def test_a_single_echo_scan_makes_no_maps(device):
    _, acquisitions, header = multi_echo([3.0])
    plugin = Maps()

    reconstruct(acquisitions, header, device=device, plugin=plugin)

    assert plugin.calls == []


@pytest.mark.parametrize(
    ("value", "anatomy"),
    [(None, "phantom"), ("0", "phantom"), ("1", "brain"), ("2", "body")],
)
def test_the_anatomy_is_the_qsm_anatomy_recon_parameter(value, anatomy):
    strings = [] if value is None else [SimpleNamespace(name="QsmAnatomy", value=value)]
    header = SimpleNamespace(
        userParameters=SimpleNamespace(
            userParameterLong=[], userParameterDouble=[], userParameterString=strings
        )
    )
    assert qsm._anatomy(header) == anatomy


def test_an_anatomy_out_of_range_is_refused():
    header = SimpleNamespace(
        userParameters=SimpleNamespace(
            userParameterLong=[],
            userParameterDouble=[],
            userParameterString=[SimpleNamespace(name="QsmAnatomy", value="3")],
        )
    )
    with pytest.raises(ValueError, match="QsmAnatomy"):
        qsm._anatomy(header)


def test_voxel_size_and_b0_come_from_the_header():
    header = calibration_header(4, 32, partitions=8)
    header.experimentalConditions = SimpleNamespace(H1resonanceFrequency_Hz=298.0e6)
    assert qsm._voxel_size(header) == pytest.approx((220 / 32, 220 / 32, 5.0))
    assert qsm._b0(header) == pytest.approx(298.0e6 / qsm.GAMMA_HZ_T)


def _vial_echoes(n=40, te=(4e-3, 8e-3, 12e-3), b0=7.0):
    """``(echoes, z, y, x)`` complex echoes of a water cylinder along z with a paramagnetic and a diamagnetic sphere."""
    import torch
    from fastqsm.lab.kernels import dipole_kernel, forward_field

    g = np.arange(n) - (n - 1) / 2
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    water = (x**2 + y**2 < (0.42 * n) ** 2) & (np.abs(z) < 0.42 * n)
    chi = np.zeros((n, n, n), np.float32)
    plus = (x + 0.18 * n) ** 2 + y**2 + z**2 < (0.1 * n) ** 2
    minus = (x - 0.18 * n) ** 2 + y**2 + z**2 < (0.1 * n) ** 2
    chi[plus], chi[minus] = 0.4, -0.2
    big = torch.zeros(2 * n, 2 * n, 2 * n)
    s = slice(n // 2, n // 2 + n)
    big[s, s, s] = torch.from_numpy(chi)
    field = forward_field(big, dipole_kernel(big.shape, (2.0, 2.0, 2.0)))[
        s, s, s
    ].numpy()
    hz = field * 1e-6 * qsm.GAMMA_HZ_T * b0
    # The vials are darker than the water, as their walls and contents make them.
    density = water * (100.0 - 20.0 * (plus | minus))
    signal = density * np.exp(-np.array(te)[:, None, None, None] / 30e-3)
    # The phase as the scanner's raw data carry it, the opposite of fast-qsm's.
    turn = qsm.PHASE_SIGN * 2.0 * np.pi * hz[None] * np.array(te)[:, None, None, None]
    xyz = signal * np.exp(1j * turn)
    return np.transpose(xyz, (0, 3, 2, 1)).astype(np.complex64), plus, minus, list(te)


def _maps_inputs(n, anatomy):
    """The context and data ``QsmRecon.maps`` takes for an ``n``-cube of 2 mm voxels at 7 T, B0 along the slices."""
    header = SimpleNamespace(
        experimentalConditions=SimpleNamespace(
            H1resonanceFrequency_Hz=7.0 * qsm.GAMMA_HZ_T
        ),
        encoding=[
            SimpleNamespace(
                reconSpace=SimpleNamespace(
                    fieldOfView_mm=SimpleNamespace(x=2.0 * n, y=2.0 * n, z=2.0 * n),
                    matrixSize=SimpleNamespace(x=n, y=n, z=n),
                )
            )
        ],
        userParameters=SimpleNamespace(
            userParameterLong=[],
            userParameterDouble=[],
            userParameterString=[
                SimpleNamespace(
                    name="QsmAnatomy", value=str(qsm.ANATOMIES.index(anatomy))
                )
            ],
        ),
    )
    reference = SimpleNamespace(
        read_dir=(0.0, 0.0, 0.0), phase_dir=(0.0, 0.0, 0.0), slice_dir=(0.0, 0.0, 1.0)
    )
    context = SimpleNamespace(header=header, device="cpu")
    data = SimpleNamespace(data=SimpleNamespace(reference=reference))
    return context, data


#: The maps of each anatomy, in the order they are returned.
MAPS = {
    "phantom": ["rss", "t2star", "qsm"],
    "brain": ["rss", "t2star", "qsm", "swi", "pcs", "dcs"],
    "body": ["rss", "t2star", "qsm", "swi"],
}


@pytest.mark.parametrize("anatomy", qsm.ANATOMIES)
def test_swi_is_made_outside_a_phantom_and_decompose_for_the_brain_alone_in_series_order(
    anatomy, monkeypatch
):
    pytest.importorskip("fastqsm")
    from fastqsm import pipeline

    calls = []

    def run(magnitude, phase, te, voxel, **kwargs):
        calls.append(kwargs)
        volume = np.ones(magnitude.shape[1:], np.float32)
        names = ("chi", "chi_masked", "local_field_ppm", "pcs", "dcs")
        return SimpleNamespace(maps=dict.fromkeys(names, volume), info={})

    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(qsm, "_t2star_ms", lambda m, p, te: np.zeros(m.shape[1:]))
    echoes, _, _, te = _vial_echoes(n=16)
    context, data = _maps_inputs(16, anatomy)

    results = QsmRecon().maps(context, data, echoes, te)

    assert [result.series_index for result in results] == [
        qsm.SERIES[name] for name in MAPS[anatomy]
    ]
    (kwargs,) = calls
    assert kwargs["anatomy"] == {"phantom": "phantom", "brain": "head"}.get(
        anatomy, anatomy
    )
    assert (kwargs.get("phantom_inversion") == "medi") is (anatomy == "phantom")
    if anatomy != "phantom":
        swi = {r.series_index: r for r in results}[qsm.SERIES["swi"]]
        assert swi.data.shape == echoes.shape[1:]
        assert swi.attributes["SeriesDescriptionAdditional"] == "_SWI_MINIP"


@pytest.mark.parametrize("anatomy", ["brain", "body"])
def test_the_brain_swi_mask_comes_from_the_local_field_and_the_body_one_from_the_echo(
    anatomy, monkeypatch
):
    fastqsm = pytest.importorskip("fastqsm")
    from fastqsm import pipeline

    local = np.full((16, 16, 16), 0.1, np.float32)

    def run(magnitude, phase, te, voxel, **kwargs):
        volume = np.ones(magnitude.shape[1:], np.float32)
        names = ("chi", "chi_masked", "pcs", "dcs")
        maps = dict.fromkeys(names, volume) | {"local_field_ppm": local}
        return SimpleNamespace(maps=maps, info={})

    phases = []

    def swi(image, voxel, phase=None):
        phases.append(phase)
        return SimpleNamespace(mip=np.abs(image))

    monkeypatch.setattr(pipeline, "run", run)
    monkeypatch.setattr(fastqsm, "swi", swi)
    monkeypatch.setattr(qsm, "_t2star_ms", lambda m, p, te: np.zeros(m.shape[1:]))
    echoes, _, _, te = _vial_echoes(n=16)
    context, data = _maps_inputs(16, anatomy)

    QsmRecon().maps(context, data, echoes, te)

    (phase,) = phases
    if anatomy == "body":
        assert phase is None
    else:
        b0 = qsm._b0(context.header)
        nearest = int(np.argmin([abs(t - qsm.SWI_TE_3T * 3.0 / b0) for t in te]))
        expected = 0.1 * 2 * np.pi * qsm.GAMMA_HZ_T * 1e-6 * b0 * te[nearest]
        np.testing.assert_allclose(phase, expected, rtol=1e-5)


def test_the_phantom_maps_are_rss_t2star_and_a_medi_qsm_with_positive_paramagnetic_vials():
    pytest.importorskip("fastqsm")
    pytest.importorskip("scipy")
    echoes, plus, minus, te = _vial_echoes()
    context, data = _maps_inputs(echoes.shape[-1], "phantom")

    results = QsmRecon().maps(context, data, echoes, te)

    series = {result.series_index: result for result in results}
    assert set(series) == {qsm.SERIES[name] for name in MAPS["phantom"]}
    t2 = np.transpose(series[qsm.SERIES["t2star"]].data, (2, 1, 0))
    assert np.median(t2[plus]) == pytest.approx(30.0, rel=0.05)
    assert t2.max() <= 1e3 / qsm.R2STAR_FLOOR
    chi = np.transpose(series[qsm.SERIES["qsm"]].data, (2, 1, 0))
    assert np.median(chi[plus]) == pytest.approx(0.4, rel=0.2)
    assert np.median(chi[minus]) == pytest.approx(-0.2, rel=0.2)


def test_t2star_masks_the_object_on_a_real_rss_of_the_echo_magnitudes(monkeypatch):
    import sys
    import types

    seen = {}

    def object_mask(rss):
        seen["dtype"] = rss.dtype
        return np.ones(rss.shape, bool)

    class Fit:
        def __init__(self, magnitude):
            self.r2star = np.full(magnitude.shape[1:], 40.0)

    modules = {
        "fastqsm": types.SimpleNamespace(unwrap=lambda dphi, magnitude, mask: dphi),
        "fastqsm.lab": types.ModuleType("fastqsm.lab"),
        "fastqsm.lab.compartments": types.SimpleNamespace(object_mask=object_mask),
        "fastqsm.lab.fieldfit": types.SimpleNamespace(
            echo_difference=lambda magnitude, phase: phase[1] - phase[0],
            core_fit_field=lambda magnitude, phase, dphi, te, device: Fit(magnitude),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    magnitude = np.ones((3, 4, 4, 4), np.float32)

    t2 = qsm._t2star_ms(magnitude, np.zeros_like(magnitude), [0.005, 0.01, 0.015])

    assert not np.issubdtype(seen["dtype"], np.complexfloating)
    np.testing.assert_allclose(t2, 25.0)


def test_fast_qsm_on_a_gpu_starts_after_the_solves_cached_memory_is_released(
    monkeypatch,
):
    import sys
    import types

    import bartorch
    import torch

    events = []

    def run(magnitude, phase, te, voxel, **kwargs):
        events.append(("run", kwargs["device"]))
        return SimpleNamespace(
            maps={"chi": np.ones(magnitude.shape[1:], np.float32)}, info={}
        )

    fastqsm = types.SimpleNamespace(
        pipeline=types.SimpleNamespace(run=run), swi=lambda echo, voxel: None
    )
    monkeypatch.setitem(sys.modules, "fastqsm", fastqsm)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("torch"))
    monkeypatch.setattr(bartorch, "empty_cuda_memcache", lambda: events.append("bart"))
    monkeypatch.setattr(qsm, "_t2star_ms", lambda m, p, te: np.zeros(m.shape[1:]))
    echoes = np.ones((3, 8, 8, 8), np.complex64)
    context, data = _maps_inputs(8, "phantom")
    context.device = "cuda"
    te = [0.004, 0.008, 0.012]

    QsmRecon().maps(context, data, echoes, te)

    assert sorted(events[:2]) == ["bart", "torch"]
    assert events[2:] == [("run", "cuda")]


def test_synthstrip_weights_in_the_site_library_come_before_the_environments(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("FASTQSM_SYNTHSTRIP_WEIGHTS", raising=False)
    library, prefix = tmp_path / "lib", tmp_path / "env"
    for root in (library, prefix):
        weights = root / qsm.SYNTHSTRIP_WEIGHTS
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"")
    monkeypatch.setenv("PULSERVER_SITE_PACKAGES", str(library))
    monkeypatch.setattr(qsm.sys, "prefix", str(prefix))
    assert qsm.synthstrip_weights() == str(library.resolve() / qsm.SYNTHSTRIP_WEIGHTS)
    monkeypatch.delenv("PULSERVER_SITE_PACKAGES")
    monkeypatch.setattr(qsm._site_packages, "_configured", None)
    assert qsm.synthstrip_weights() == str(prefix / qsm.SYNTHSTRIP_WEIGHTS)


def test_synthstrip_weights_are_the_named_file_else_the_shipped_one(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("FASTQSM_SYNTHSTRIP_WEIGHTS", "/named.pt")
    assert qsm.synthstrip_weights() == "/named.pt"
    monkeypatch.delenv("FASTQSM_SYNTHSTRIP_WEIGHTS")
    monkeypatch.delenv("PULSERVER_SITE_PACKAGES", raising=False)
    monkeypatch.setattr(qsm._site_packages, "_configured", None)
    monkeypatch.setattr(qsm.sys, "prefix", str(tmp_path))
    assert qsm.synthstrip_weights() is None
    shipped = tmp_path / qsm.SYNTHSTRIP_WEIGHTS
    shipped.parent.mkdir(parents=True)
    shipped.write_bytes(b"")
    assert qsm.synthstrip_weights() == str(shipped)


def test_the_rss_is_that_of_the_corrected_magnitudes_with_their_attributes():
    echoes = np.ones((2, 3, 4, 5), np.complex64)
    corrected = [
        qsm.ReconResult(
            np.full((3, 4, 5), value, np.float32),
            attributes={"ImageProcessingHistory": ["PULSERVER", "N4"]},
        )
        for value in (3.0, 4.0)
    ]

    rss = qsm._rss(echoes, corrected)

    assert rss.series_index == qsm.SERIES["rss"]
    np.testing.assert_allclose(rss.data, 5.0)
    assert rss.attributes["ImageProcessingHistory"] == ["PULSERVER", "N4"]
    assert rss.attributes["SeriesDescriptionAdditional"] == "_RSS"


@pytest.mark.parametrize(
    ("value", "solve"),
    [
        (None, (qsm.PHANTOM_WAVELET, qsm.PHANTOM_ITERATIONS)),
        ("1", (0.004, 20)),
        ("2", (0.004, 20)),
    ],
)
def test_a_phantom_is_solved_with_the_phantom_wavelet_and_iterations_and_the_rest_as_configured(
    value, solve
):
    _, acquisitions, header = multi_echo([3.0, 8.0])
    strings = [] if value is None else [SimpleNamespace(name="QsmAnatomy", value=value)]
    header.userParameters = SimpleNamespace(
        userParameterLong=[],
        userParameterDouble=[],
        userParameterString=strings,
        userParameterBase64=[],
    )
    plugin = Maps(wavelet=0.004, iterations=20)

    reconstruct(acquisitions, header, plugin=plugin)

    assert plugin.solves == [solve]


def _wave_echoes_problem(echoes=3):
    """Wave-encoded k-space of ``echoes`` decaying copies of a block, Ry2 x Rz2, with its maps and point-spread function."""
    from bartorch import linop

    gen = torch.Generator().manual_seed(0)
    shape, readout, coils = (8, 16, 16), 32, 4
    t = np.arange(readout) / readout
    k = np.stack(
        [60.0 * np.cos(2 * np.pi * 3 * t), 60.0 * np.sin(2 * np.pi * 3 * t)], axis=-1
    )
    psf = linop.WaveCalibration.from_trajectory(k, shape, (0.04, 0.08)).psf
    _, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing="ij")
    maps = torch.stack(
        [
            torch.exp(1j * (c * x + 0.5 * y) - 0.3 * (y - c / 4) ** 2)
            for c in range(coils)
        ]
    ).to(torch.complex64)
    maps = maps / (maps.abs() ** 2).sum(dim=0).sqrt()
    obj = torch.zeros(shape, dtype=torch.complex64)
    obj[2:6, 4:12, 3:13] = 1.0
    obj[3:5, 6:10, 6:10] = 2.0
    truth = torch.stack([obj * 0.8**e for e in range(echoes)])
    pattern = torch.zeros(shape[0], shape[1], readout, dtype=torch.complex64)
    pattern[::2, ::2] = 1
    pattern[1::2, 1::2] = 1
    pattern[3:5, 6:10] = 1
    encoding = linop.WaveSense(
        maps, (echoes, *shape), readout, pattern, centred=True, psf=psf
    )
    waves = encoding(truth) + 1e-4 * torch.randn(
        echoes, coils, shape[0], shape[1], readout, dtype=torch.complex64, generator=gen
    )
    return waves * pattern, maps, psf, shape, truth


@pytest.mark.parametrize("prior", ["wavelet", "llr"])
def test_wave_echoes_solved_together_reach_each_echo(prior):
    from bartorch.tools import nrmse

    from pulserver.recon.handlers.pics_wave import wave_echoes

    waves, maps, psf, shape, truth = _wave_echoes_problem()
    images = wave_echoes(waves, maps, psf, shape, 1e-4, 200, None, prior=prior)
    assert images.shape == truth.shape
    for image, echo in zip(images, truth, strict=True):
        assert float(nrmse(echo, image)) < 0.1


def test_wave_echoes_refuse_an_unknown_prior():
    from pulserver.recon.handlers.pics_wave import wave_echoes

    waves, maps, psf, shape, _ = _wave_echoes_problem(echoes=2)
    with pytest.raises(ValueError, match="'wavelet' or 'llr'"):
        wave_echoes(waves, maps, psf, shape, 1e-4, 1, None, prior="tv")


class _WaveBuffer(SimpleNamespace):
    """The parts of a dense wave-CAIPI :class:`~pulserver.recon.ReconBuffer` the echo handling reads."""

    def readouts(self):
        z, y = np.nonzero(self.mask.any(axis=-1))
        return np.stack([z, y], -1), self.mask[z, y], self.kspace[:, z, y]

    def release(self):
        self.kspace = np.zeros((0,), np.complex64)


def _wave_unit(kspace, echo):
    idx = SimpleNamespace(contrast=echo, slice=0, phase=0, set=0, repetition=0)
    buffer = _WaveBuffer(
        kspace=np.ascontiguousarray(kspace.numpy()),
        mask=kspace.abs().sum(dim=0).numpy() > 0,
        origin={},
        image_shape=None,
        reference=SimpleNamespace(idx=idx),
    )
    return SimpleNamespace(data=buffer)


def _wave_plugin(monkeypatch, shape, maps, psf, **kwargs):
    plugin = QsmRecon(joint_echoes=True, **kwargs)
    operands, held = [], []
    monkeypatch.setattr(
        plugin,
        "wave_operands",
        lambda data: operands.append(data) or (shape, None, maps, psf),
    )
    monkeypatch.setattr(
        plugin, "unit_results", lambda context, data, buffer, image: image
    )
    monkeypatch.setattr(
        plugin,
        "_held",
        lambda context, data, te, result: held.append((data, result)) or [],
    )
    return plugin, operands, held


def _wave_stream(plugin, waves, shape):
    units = [_wave_unit(w, e) for e, w in enumerate(waves)]
    for unit in units:
        unit.data.image_shape = shape
        out = plugin._wave_echo(
            SimpleNamespace(device=None),
            unit,
            [0.005 * (e + 1) for e in range(len(waves))],
        )
    return units, out


def test_a_wave_volumes_echoes_are_solved_together_over_the_first_echos_operands(
    monkeypatch,
):
    waves, maps, psf, shape, truth = _wave_echoes_problem()
    plugin, operands, held = _wave_plugin(
        monkeypatch, shape, maps, psf, wavelet=1e-4, iterations=200
    )
    units, _ = _wave_stream(plugin, waves, shape)
    assert operands == [units[0]]
    assert [data for data, _ in held] == units
    for (_, image), echo in zip(held, truth.numpy(), strict=True):
        assert np.linalg.norm(image - echo) / np.linalg.norm(echo) < 0.1


def test_a_placed_wave_echo_releases_its_kspace_and_nothing_returns_before_the_last(
    monkeypatch,
):
    waves, maps, psf, shape, _ = _wave_echoes_problem(echoes=2)
    plugin, _, held = _wave_plugin(monkeypatch, shape, maps, psf, iterations=1)
    unit = _wave_unit(waves[0], 0)
    unit.data.image_shape = shape
    assert plugin._wave_echo(SimpleNamespace(device=None), unit, [0.005, 0.01]) == []
    assert unit.data.kspace.size == 0
    assert held == []


def test_wave_echoes_that_sample_different_whole_readouts_are_solved_together(
    monkeypatch,
):
    waves, maps, psf, shape, truth = _wave_echoes_problem(echoes=2)
    waves[1, :, 0, 0] = 0
    plugin, _, held = _wave_plugin(
        monkeypatch, shape, maps, psf, wavelet=1e-4, iterations=200
    )
    solved = []
    from pulserver.recon.handlers import qsm as module

    original = module.wave_echoes

    def spy(waves_, *args, **kwargs):
        solved.append(int(waves_.shape[0]))
        return original(waves_, *args, **kwargs)

    monkeypatch.setattr(module, "wave_echoes", spy)
    _wave_stream(plugin, waves, shape)
    assert solved == [2]
    for (_, image), echo in zip(held, truth.numpy(), strict=True):
        assert np.linalg.norm(image - echo) / np.linalg.norm(echo) < 0.1


def test_a_wave_echo_keeps_only_its_sampled_readouts(monkeypatch):
    waves, maps, psf, shape, _ = _wave_echoes_problem(echoes=2)
    plugin, _, _ = _wave_plugin(monkeypatch, shape, maps, psf, iterations=1)
    unit = _wave_unit(waves[0], 0)
    unit.data.image_shape = shape
    plugin._wave_echo(SimpleNamespace(device=None), unit, [0.005, 0.01])
    (volume,) = plugin._waves.values()
    lines = int((waves[0].abs().sum(dim=(0, -1)) > 0).sum())
    assert volume.samples[0].shape == (maps.shape[0], lines, waves.shape[-1])


def test_wave_echoes_solved_on_their_readouts_match_the_grid_solve():
    from pulserver.recon.handlers.pics_wave import wave_echoes

    waves, maps, psf, shape, _ = _wave_echoes_problem()
    z, y = torch.nonzero(waves[0].abs().sum(dim=(0, -1)) > 0, as_tuple=True)
    readouts = waves[:, :, z, y].clone()
    grid = wave_echoes(waves.clone(), maps, psf, shape, 1e-4, 50, None)
    lines = wave_echoes(
        readouts, maps, psf, shape, 1e-4, 50, None, positions=torch.stack([z, y], -1)
    )
    assert float((grid - lines).abs().max() / grid.abs().max()) < 1e-4


def test_wave_echoes_with_partly_sampled_readouts_are_solved_on_the_grid(monkeypatch):
    waves, maps, psf, shape, truth = _wave_echoes_problem(echoes=2)
    waves[:, :, 0, 0, :4] = 0
    plugin, _, held = _wave_plugin(
        monkeypatch, shape, maps, psf, wavelet=1e-4, iterations=200
    )
    from pulserver.recon.handlers import qsm as module

    seen = []
    original = module.wave_echoes

    def spy(waves_, *args, **kwargs):
        seen.append(sorted(k for k in ("pattern", "positions") if k in kwargs))
        return original(waves_, *args, **kwargs)

    monkeypatch.setattr(module, "wave_echoes", spy)
    _wave_stream(plugin, waves, shape)
    assert seen == [["pattern"]]
    for (_, image), echo in zip(held, truth.numpy(), strict=True):
        assert np.linalg.norm(image - echo) / np.linalg.norm(echo) < 0.1


def test_a_wave_echo_solved_alone_releases_its_kspace_once_its_image_is_made(
    monkeypatch,
):
    from pulserver.recon.handlers.pics import PicsRecon

    waves, _, _, _, _ = _wave_echoes_problem(echoes=2)
    unit = _wave_unit(waves[0], 0)
    unit.data.space = SimpleNamespace(cartesian=False)
    seen = []
    monkeypatch.setattr(
        PicsRecon,
        "recon",
        lambda self, context, branch, data: seen.append(data.data.kspace.size) or [],
    )
    header = SimpleNamespace(sequenceParameters=SimpleNamespace(TE=[5.0, 10.0]))

    QsmRecon(joint_echoes=False).recon(SimpleNamespace(header=header), "imaging", unit)

    assert seen and seen[0] > 0
    assert unit.data.kspace.size == 0


def test_identical_wave_echoes_solved_jointly_match_one_echo_solved_alone():
    from pulserver.recon.handlers.pics_wave import wave_echoes

    waves, maps, psf, shape, _ = _wave_echoes_problem(echoes=1)
    alone = wave_echoes(waves.clone(), maps, psf, shape, 0.05, 50, None)
    copies = waves.expand(4, *waves.shape[1:]).clone()
    joint = wave_echoes(copies, maps, psf, shape, 0.05, 50, None)
    for echo in joint:
        assert float((echo - alone[0]).abs().max() / alone.abs().max()) < 1e-4


def test_a_compact_wave_buffer_is_laid_on_the_volume_grid_as_a_dense_one():
    from pulserver.recon.handlers.pics_wave import _volume

    waves, _, _, shape, _ = _wave_echoes_problem(echoes=1)
    kspace = waves[0].numpy()
    z, y = np.nonzero(np.abs(kspace).sum(axis=(0, -1)) > 0)
    dense = SimpleNamespace(
        kspace=kspace, mask=np.abs(kspace).sum(axis=0) > 0, origin={}, compact=False
    )
    compact = SimpleNamespace(
        mask=dense.mask,
        origin={},
        compact=True,
        readouts=lambda: (np.stack([z, y], -1), dense.mask[z, y], kspace[:, z, y]),
    )
    np.testing.assert_array_equal(_volume(compact, shape), _volume(dense, shape))


def test_a_compact_wave_echo_solved_alone_is_the_image_of_its_dense_grid():
    from pulserver.recon.handlers.pics_wave import PicsWaveRecon

    waves, maps, psf, shape, _ = _wave_echoes_problem(echoes=1)
    kspace = waves[0].numpy()
    z, y = np.nonzero(np.abs(kspace).sum(axis=(0, -1)) > 0)
    mask = np.abs(kspace).sum(axis=0) > 0
    dense = SimpleNamespace(kspace=kspace, mask=mask, origin={}, compact=False)
    compact = SimpleNamespace(
        mask=mask,
        origin={},
        compact=True,
        readouts=lambda: (np.stack([z, y], -1), mask[z, y], kspace[:, z, y]),
    )
    recon = PicsWaveRecon()
    recon.wave_operands = lambda data: (shape, kspace.copy(), maps, psf)
    context = SimpleNamespace(device=None)
    images = [
        recon.wave_image(context, SimpleNamespace(data=buffer))
        for buffer in (dense, compact)
    ]
    np.testing.assert_allclose(
        images[1], images[0], atol=1e-5 * float(np.abs(images[0]).max())
    )


def _shifted_echoes_problem(echoes=3):
    """Wave-encoded readouts of decaying echoes, each echo on the Rz3 lattice of the one before displaced by one partition."""
    from bartorch import linop

    _, maps, psf, shape, truth = _wave_echoes_problem(echoes)
    readout = int(psf.shape[-1])
    gen = torch.Generator().manual_seed(1)
    positions, samples = [], []
    for e in range(echoes):
        lines = torch.tensor(
            [
                [z, y]
                for z in range(shape[0])
                for y in range(shape[1])
                if (z - e - y) % 3 == 0 or (3 <= z < 5 and 6 <= y < 10)
            ]
        )
        encoding = linop.WaveSense(
            maps, shape, readout, centred=True, psf=psf, positions=lines
        )
        clean = encoding(truth[e])
        positions.append(lines)
        samples.append(
            clean + 1e-4 * torch.randn(clean.shape, dtype=clean.dtype, generator=gen)
        )
    return torch.stack(positions), torch.stack(samples), maps, psf, shape, truth


def test_echoes_on_one_set_of_lines_given_per_echo_are_the_shared_lines_solve():
    from pulserver.recon.handlers.pics_wave import wave_echoes

    waves, maps, psf, shape, _ = _wave_echoes_problem()
    z, y = torch.nonzero(waves[0].abs().sum(dim=(0, -1)) > 0, as_tuple=True)
    lines = torch.stack([z, y], -1)
    readouts = waves[:, :, z, y]
    shared = wave_echoes(
        readouts.clone(), maps, psf, shape, 1e-4, 50, None, positions=lines
    )
    own = wave_echoes(
        readouts.clone(),
        maps,
        psf,
        shape,
        1e-4,
        50,
        None,
        positions=lines.expand(waves.shape[0], -1, -1),
    )
    assert float((shared - own).abs().max() / shared.abs().max()) < 1e-4


@pytest.mark.parametrize("prior", ["wavelet", "llr"])
def test_echoes_on_shifted_lattices_solved_together_reach_each_echo(prior):
    from bartorch.tools import nrmse

    from pulserver.recon.handlers.pics_wave import wave_echoes

    positions, samples, maps, psf, shape, truth = _shifted_echoes_problem()
    images = wave_echoes(
        samples, maps, psf, shape, 1e-4, 200, None, prior=prior, positions=positions
    )
    assert images.shape == truth.shape
    for image, echo in zip(images, truth, strict=True):
        assert float(nrmse(echo, image)) < 0.1


def test_a_qsm_scan_whose_echoes_read_shifted_lattices_solves_them_together(
    monkeypatch,
):
    positions, samples, maps, psf, shape, _ = _shifted_echoes_problem()
    waves = torch.zeros(
        (*samples.shape[:2], *shape[:2], samples.shape[-1]), dtype=torch.complex64
    )
    for e in range(len(positions)):
        waves[e][:, positions[e][:, 0], positions[e][:, 1]] = samples[e]
    plugin, _, _ = _wave_plugin(
        monkeypatch, shape, maps, psf, wavelet=1e-4, iterations=5
    )
    from pulserver.recon.handlers import qsm as module

    seen = []
    original = module.wave_echoes

    def spy(waves_, *args, **kwargs):
        seen.append(tuple(kwargs["positions"].shape))
        return original(waves_, *args, **kwargs)

    monkeypatch.setattr(module, "wave_echoes", spy)
    _wave_stream(plugin, waves, shape)
    assert seen == [(3, max(len(p) for p in positions), 2)]
