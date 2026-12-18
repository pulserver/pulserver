"""Multi-echo 3D gradient echo: the root sum of squares of the echoes, T2*, QSM and, outside a phantom, SWI with fast-qsm once every echo is in."""

from __future__ import annotations

__all__ = ["ANATOMIES", "PLUGIN", "SERIES", "QsmRecon"]

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from pulserver.mrd import user_parameter
from pulserver.recon import ReconData

from ... import _site_packages
from ..plugin import ReconContext, ReconResult
from .pics import (
    IMAGINARY_SERIES,
    MAGNITUDE_SERIES,
    REAL_SERIES,
    PicsRecon,
    averaged,
    compressed,
    partial_fourier_axes,
    pics_echoes,
)
from .pics_wave import WaveCaipi, _sampled_readouts, wave_echoes

_log = logging.getLogger(__name__)

#: The anatomies of the ``QsmAnatomy`` recon parameter, by its value.
ANATOMIES = ("phantom", "brain", "body")

#: The series of each map. The echoes of a multi-echo scan, ``pics``'s
#: magnitude, real and imaginary series 0 to 2, are not sent.
SERIES = {
    "rss": 3,
    "t2star": 4,
    "qsm": 5,
    "swi": 6,
    "pcs": 8,
    "dcs": 9,
}

#: Gyromagnetic ratio of 1H over 2 pi, Hz/T.
GAMMA_HZ_T = 42.57747892e6

#: Sign that turns the phase of this reconstruction's images into fast-qsm's
#: convention, phase growing with frequency. GE raw data reconstructed here
#: carry the opposite sign: with 1, the paramagnetic Gd vials of a phantom map
#: negative.
PHASE_SIGN = -1

#: Least R2* (1/s) a voxel reports a T2* for; below it the decay over the echo
#: train is indistinguishable from none. One DICOM rescale serves the whole
#: series, so an unbounded T2* would leave every realistic value at zero.
R2STAR_FLOOR = 1.0

#: Wavelet weight and iterations of the echoes' ``pics`` solve for a phantom.
#: At wave-CAIPI R 15 the shipped ``pics`` weight shrinks the weak late echoes,
#: steepening the decay and hiding vials from fast-qsm's compartment search.
PHANTOM_WAVELET = 0.001
PHANTOM_ITERATIONS = 100

#: Where FreeSurfer's SynthStrip weights are installed, under the site library
#: (``pulserver site install``) or under the Python environment's prefix.
SYNTHSTRIP_WEIGHTS = "share/fastqsm/synthstrip.1.pt"

#: Echo time of the SWI echo at 3 T, scaled by 3 T / B0.
SWI_TE_3T = 20e-3


class QsmRecon(WaveCaipi, PicsRecon):
    """Once the last echo of a volume is in, the maps of the anatomy the sequence states; the echoes themselves are not sent.

    From :class:`~pulserver.recon.handlers.pics_wave.WaveCaipi` and
    :class:`~pulserver.recon.handlers.pics.PicsRecon` it keeps the per-echo image,
    wave-CAIPI or Cartesian; it overrides ``recon`` and ``maps`` to turn the
    echoes of a volume into maps, and ``spawn`` to give each series its own echo
    store.

    The anatomy is the ``QsmAnatomy`` recon parameter of the header (0
    phantom, 1 brain, 2 body), as ``gre_multiecho3d`` states it. Each echo
    ``pics`` makes, its intensity-corrected magnitude and its complex image,
    is kept until the last echo of its slice and loop position closes. Then,
    each its own series (:data:`SERIES`):

    - every anatomy: the root sum of squares of the echo magnitudes, and T2*
      (ms) of the whole object from the field fit of fast-qsm;
    - phantom: QSM by PDF and MEDI+0 referenced to the water
      (``fastqsm.pipeline.run(anatomy="phantom", phantom_inversion="medi")``);
    - brain: QSM by V-SHARP and iLSQR inside the SynthStrip brain mask, the
      DECOMPOSE paramagnetic and diamagnetic component susceptibilities, and
      the minimum intensity projection of SWI from the echo nearest
      :data:`SWI_TE_3T` scaled to B0, its phase mask from the local field;
    - body: QSM by mask-free TFI (``anatomy="body"``) and the SWI minimum
      intensity projection with a homodyne-filtered phase mask.

    A single-echo scan is ``pics``'s magnitude image alone.

    The maps are returned in the order of their series index, the same for
    every anatomy, so a DICOM builder that numbers series by arrival numbers
    each map alike whatever the anatomy.

    The B0 direction in the image axes is that of the unit's reference
    acquisition, B0 is the header's resonance frequency over gamma, the echo
    times are the header's, and the phase sign is :data:`PHASE_SIGN`. A
    partial-Fourier axis leaves ``pics`` a real image without the field's
    phase, so the scan must sample k-space fully. The
    SynthStrip weights are those of :func:`synthstrip_weights`. Without
    fast-qsm the plugin makes the root sum of squares alone and logs why.

    With ``joint_echoes``, the echoes of a volume are solved together once
    the last is in: one encoding over the echoes and one data scaling
    (:func:`~pulserver.recon.handlers.pics.pics_echoes`, the wavelet
    coefficients of the echoes kept or zeroed together). A wave-CAIPI volume
    takes the first echo's maps and point-spread function for every echo,
    and ``joint_prior`` couples the echoes
    (:func:`~pulserver.recon.handlers.pics_wave.wave_echoes`). Without it, and for
    echoes that sample different lines or a Cartesian partial-Fourier axis,
    each echo is its own ``pics`` solve.

    Each echo is Fermi filtered and corrected for gradient nonlinearity as a
    complex image, and its magnitude series alone is divided by the receive
    field (:class:`~pulserver.recon.Corrections`). The maps are made from the
    real and imaginary series, which the receive field does not divide, so
    the phase, the masks and the weights are those of the echoes as
    reconstructed.

    Parameters
    ----------
    joint_echoes : bool, default=True
        Solve the echoes of a volume together.
    phantom_wavelet : float, default=PHANTOM_WAVELET
        ``wavelet`` of a stream whose anatomy is ``phantom``, in place of that
        of ``kwargs``.
    phantom_iterations : int, default=PHANTOM_ITERATIONS
        ``iterations`` of a stream whose anatomy is ``phantom``.
    joint_prior : {"wavelet", "llr"}, default="wavelet"
        Prior of wave-CAIPI echoes solved together, of weight ``wavelet``.
    joint_block : int, default=8
        Block edge of the ``"llr"`` prior.
    **kwargs
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
    """

    # The echoes of a wave-CAIPI volume fill together and each samples a few
    # percent of its grid; on the grid they would all be held at once.
    compact_buffers = True

    def __init__(
        self,
        joint_echoes: bool = True,
        phantom_wavelet: float = PHANTOM_WAVELET,
        phantom_iterations: int = PHANTOM_ITERATIONS,
        joint_prior: str = "wavelet",
        joint_block: int = 8,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.joint_echoes = joint_echoes
        self.joint_prior = joint_prior
        self.joint_block = joint_block
        self.phantom_wavelet = phantom_wavelet
        self.phantom_iterations = phantom_iterations
        self._solve = (self.wavelet, self.iterations)
        self._echoes: dict[tuple[int, ...], dict[int, tuple[np.ndarray, Any]]] = {}
        self._kspace: dict[tuple[int, ...], dict[int, tuple[Any, ...]]] = {}
        self._waves: dict[tuple[int, ...], _WaveVolume] = {}

    def startup(self, context: ReconContext) -> None:
        super().startup(context)
        self.wavelet, self.iterations = (
            (self.phantom_wavelet, self.phantom_iterations)
            if _anatomy(context.header) == "phantom"
            else self._solve
        )

    def spawn(self) -> QsmRecon:
        clone = super().spawn()
        clone._echoes = {}
        clone._kspace = {}
        clone._waves = {}
        return clone

    def recon(
        self, context: ReconContext, branch: str, data: ReconData
    ) -> list[ReconResult] | ReconResult | None:
        te = _echo_times(context.header)
        buffer = data.data
        if (
            not self.joint_echoes
            or len(te) < 2
            or buffer is None
            or not (buffer.space.cartesian or data.ref is not None)
            or not self._contrasts_are_images(context, buffer)
        ):
            result = super().recon(context, branch, data)
            if buffer is not None and not buffer.space.cartesian:
                # The runtime keeps every closed unit until all that closed
                # together are reconstructed: free each echo's grid once used.
                buffer.release()
            return self._held(context, data, te, result)
        data = compressed(context, data, self.virtual_coils)
        buffer = data.data
        if not buffer.space.cartesian:
            return self._wave_echo(context, data, te)
        held = self._kspace.setdefault(_position(data), {})
        held[int(buffer.reference.idx.contrast)] = (averaged(buffer), buffer, data)
        if len(held) < len(te):
            return []
        del self._kspace[_position(data)]
        units = [held[echo] for echo in sorted(held)]
        joint = self._joint_images(context, units)
        out: list[ReconResult] | ReconResult | None = []
        for echo, (kspace, buffer_, data_) in enumerate(units):
            if joint is None:
                image = self.image(kspace, buffer_.image_shape, context, data_)
            else:
                image = self._filtered(joint[echo])
            out = self._held(
                context, data_, te, self.unit_results(context, data_, buffer_, image)
            )
        return out

    def _joint_images(
        self, context: ReconContext, units: list[tuple[Any, ...]]
    ) -> np.ndarray | None:
        """Return the complex images ``(echoes, ...)`` of the echoes' ``(kspace, buffer, data)`` solved together, cropped and not yet filtered; ``None`` where the echoes sample different lines or an axis is partial Fourier."""
        import torch

        volumes = torch.stack(
            [
                torch.from_numpy(
                    np.ascontiguousarray(
                        kspace if kspace.ndim == 4 else kspace[:, None],
                        dtype=np.complex64,
                    )
                )
                for kspace, _, _ in units
            ]
        )
        sampled = volumes.abs().sum(dim=1) > 0
        if bool((sampled != sampled[:1]).any()) or partial_fourier_axes(
            sampled[0].numpy()
        ):
            _log.info("qsm: echoes solved one at a time")
            return None
        _, buffer, data = units[-1]
        maps = self.unit_maps(context, data, volumes[0])
        images = pics_echoes(
            volumes, maps, sampled[0], self.wavelet, self.iterations, context.device
        ).numpy()
        if units[0][0].ndim == 3:
            images = images[:, 0]
        shape = buffer.image_shape[-images.ndim + 1 :]
        import bartorch

        cropped = bartorch.resize(torch.as_tensor(images), (len(images), *shape))
        return cropped.numpy()

    def _wave_echo(
        self, context: ReconContext, data: ReconData, te: list[float]
    ) -> list[ReconResult] | ReconResult | None:
        """Keep one compressed wave-CAIPI echo's sampled readouts; solve the echoes at the last and return :meth:`_held`'s result, nothing before.

        Each echo keeps only its sampled readouts ``(coils, lines, readout)``
        and their ``(z, y)`` lines, and its k-space is released once they are
        taken. The operands are those of the first echo. Echoes that sample
        the same lines are solved together
        (:func:`~pulserver.recon.handlers.pics_wave.wave_echoes`), each echo alone
        over its own lines otherwise.
        """
        buffer = data.data
        echo = int(buffer.reference.idx.contrast)
        volume = self._waves.get(_position(data))
        if volume is None:
            volume = _WaveVolume(tuple(buffer.image_shape))
            self._waves[_position(data)] = volume
        if echo == 0:
            _, _, volume.maps, volume.psf = self.wave_operands(data)
        volume.lines[echo], volume.readouts[echo], volume.samples[echo] = (
            _sampled_readouts(buffer)
        )
        buffer.release()
        volume.units[echo] = (buffer, data)
        if len(volume.units) < len(te):
            return []
        del self._waves[_position(data)]
        images = self._wave_images(context, volume)
        out: list[ReconResult] | ReconResult | None = []
        for e in sorted(volume.units):
            buffer_, data_ = volume.units[e]
            out = self._held(
                context,
                data_,
                te,
                self.unit_results(context, data_, buffer_, self._filtered(images[e])),
            )
        return out

    def _wave_images(self, context: ReconContext, volume: _WaveVolume) -> np.ndarray:
        """Return the complex images ``(echoes, z, y, x)`` of a volume's kept wave-CAIPI readouts, not yet filtered."""
        import torch

        echoes = sorted(volume.lines)
        first = volume.lines[echoes[0]]
        whole = all(volume.readouts[e].all() for e in echoes)
        same = all(
            np.array_equal(volume.lines[e], first)
            and np.array_equal(volume.readouts[e], volume.readouts[echoes[0]])
            for e in echoes
        )
        _log.info(
            "qsm: %d wave-CAIPI echoes solved %s (%s)",
            len(echoes),
            "together" if same or whole else "one at a time",
            self.joint_prior,
        )
        if whole and not same:
            positions, samples = _own_readouts(volume, echoes)
            return wave_echoes(
                samples,
                volume.maps,
                volume.psf,
                volume.shape,
                self.wavelet,
                self.iterations,
                context.device,
                prior=self.joint_prior,
                block=self.joint_block,
                positions=positions,
            ).numpy()
        groups = [echoes] if same else [[e] for e in echoes]
        images = []
        for group in groups:
            lines, readouts = volume.lines[group[0]], volume.readouts[group[0]]
            samples = torch.from_numpy(np.stack([volume.samples[e] for e in group]))
            for e in group:
                del volume.samples[e]
            if readouts.all():
                sampling = {"positions": torch.from_numpy(lines)}
                waves = samples
            else:
                waves, pattern = _on_grid(samples, lines, readouts, volume.shape)
                sampling = {"pattern": pattern}
            del samples
            images.append(
                wave_echoes(
                    waves,
                    volume.maps,
                    volume.psf,
                    volume.shape,
                    self.wavelet,
                    self.iterations,
                    context.device,
                    prior=self.joint_prior,
                    block=self.joint_block,
                    **sampling,
                ).numpy()
            )
        return np.concatenate(images)

    def _held(
        self,
        context: ReconContext,
        data: ReconData,
        te: list[float],
        result: list[ReconResult] | ReconResult | None,
    ) -> list[ReconResult] | ReconResult | None:
        """Keep the complex image of one echo's ``pics`` series; return the maps once its volume's last echo is in, nothing before, and the series of a scan that makes no maps as they are."""
        if not isinstance(result, list):
            return result
        parts = {r.series_index: r for r in result}
        if len(te) < 2 or REAL_SERIES not in parts or IMAGINARY_SERIES not in parts:
            return [
                r
                for r in result
                if r.series_index not in (REAL_SERIES, IMAGINARY_SERIES)
            ]
        real = np.asarray(parts[REAL_SERIES].data)
        image = np.empty(real.shape, np.complex64)
        image.real, image.imag = real, np.asarray(parts[IMAGINARY_SERIES].data)
        echo = int(data.data.reference.idx.contrast)
        position = _position(data)
        held = self._echoes.setdefault(position, {})
        held[echo] = (image, parts.get(MAGNITUDE_SERIES))
        if len(held) < len(te):
            return []
        del self._echoes[position]
        order = sorted(held)
        echoes = np.empty((len(order), *held[order[0]][0].shape), np.complex64)
        corrected = []
        for n, echo in enumerate(order):
            image, magnitude = held.pop(echo)
            echoes[n] = image
            corrected.append(magnitude)
        return self.maps(
            context, data, echoes, te, None if None in corrected else corrected
        )

    def maps(
        self,
        context: ReconContext,
        data: ReconData,
        echoes: np.ndarray,
        te: list[float],
        magnitudes: list[ReconResult] | None = None,
    ) -> list[ReconResult]:
        """Return the maps of ``(echoes, z, y, x)`` complex images at echo times ``te`` (s).

        ``magnitudes`` are ``pics``'s magnitude results of the echoes, whose
        intensity correction the root sum of squares takes; without them it
        is that of the echoes as given.
        """
        rss = _rss(echoes, magnitudes)
        try:
            import torch
            from fastqsm import pipeline, swi
        except ImportError as error:
            _log.warning(
                "qsm: fast-qsm is not installed, root sum of squares only (%s)", error
            )
            return [rss]
        header = context.header
        anatomy = _anatomy(header)
        b0 = _b0(header)
        reference = data.data.reference
        # B0 is the z axis of the patient frame the direction cosines are in.
        b0_dir = (
            float(reference.read_dir[2]),
            float(reference.phase_dir[2]),
            float(reference.slice_dir[2]),
        )
        voxel = _voxel_size(header)
        # fast-qsm takes (echo, x, y, z); the images are (echo, z, y, x).
        xyz = np.transpose(echoes, (0, 3, 2, 1))
        magnitude = np.abs(xyz, out=np.empty(xyz.shape, np.float32))
        phase = np.arctan2(xyz.imag, xyz.real, out=np.empty(xyz.shape, np.float32))
        phase *= PHASE_SIGN
        device = context.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if str(device).startswith("cuda"):
            # The echo solve's cached blocks, torch's and BART's, would otherwise
            # stay reserved under fast-qsm's own peak on a 16 GB recon GPU.
            import bartorch

            bartorch.empty_cuda_memcache()
            torch.cuda.empty_cache()

        def back(volume: Any) -> np.ndarray:
            if hasattr(volume, "detach"):
                array = volume.detach().cpu().numpy()
            else:
                array = volume
            return np.ascontiguousarray(
                np.transpose(np.asarray(array, np.float32), (2, 1, 0))
            )

        def result(name: str, volume: Any, tag: str) -> ReconResult:
            return ReconResult(
                back(volume),
                series_index=SERIES[name],
                attributes={
                    "ImageProcessingHistory": ["PULSERVER", "PYTHON", "FASTQSM"],
                    "SeriesDescriptionAdditional": f"_{tag}",
                },
            )

        out = [rss, result("t2star", _t2star_ms(magnitude, phase, te), "T2STAR")]
        target = SWI_TE_3T * 3.0 / b0
        nearest = int(np.argmin([abs(t - target) for t in te]))
        swi_echo = np.ascontiguousarray(
            xyz[nearest] if PHASE_SIGN == 1 else np.conj(xyz[nearest])
        )
        common = {"b0": b0, "b0_dir": b0_dir, "device": device}
        if anatomy == "phantom":
            run = pipeline.run(
                magnitude,
                phase,
                te,
                voxel,
                anatomy="phantom",
                phantom_inversion="medi",
                **common,
            )
            out.append(result("qsm", run.maps["chi"], "QSM_MEDI0"))
        elif anatomy == "body":
            run = pipeline.run(magnitude, phase, te, voxel, anatomy="body", **common)
            out.append(result("qsm", run.maps["chi"], "QSM"))
            out.append(result("swi", swi(swi_echo, voxel).mip, "SWI_MINIP"))
        else:
            run = pipeline.run(
                magnitude,
                phase,
                te,
                voxel,
                anatomy="head",
                synthstrip_weights=synthstrip_weights(),
                **common,
            )
            out.append(result("qsm", run.maps["chi_masked"], "QSM"))
            # The local field weights the veins without the phase wraps a homodyne
            # filter leaves near the sinuses; outside the brain mask it is zero.
            local = np.asarray(run.maps["local_field_ppm"], np.float32)
            radians = local * (2 * np.pi * GAMMA_HZ_T * 1e-6 * b0 * te[nearest])
            sw = swi(swi_echo, voxel, phase=radians)
            out.append(result("swi", sw.mip, "SWI_MINIP"))
            out.append(result("pcs", run.maps["pcs"], "PCS"))
            out.append(result("dcs", run.maps["dcs"], "DCS"))
        swi_note = ""
        if anatomy != "phantom":
            swi_note = f", SWI from echo {nearest} (TE {1e3 * te[nearest]:.1f} ms)"
        _log.info(
            "qsm: %s maps in %s s on %s%s",
            anatomy,
            run.info.get("total_s"),
            device,
            swi_note,
        )
        return sorted(out, key=lambda map_: map_.series_index)


def _rss(echoes: np.ndarray, magnitudes: list[ReconResult] | None) -> ReconResult:
    """Return the root sum of squares over echoes, of ``magnitudes`` with their attributes where given."""
    import bartorch as bt
    import torch

    if magnitudes is None:
        stack = np.abs(echoes)
        attributes = {"ImageProcessingHistory": ["PULSERVER", "PYTHON"]}
    else:
        stack = np.stack([np.asarray(m.data) for m in magnitudes])
        attributes = dict(magnitudes[0].attributes)
    rss = (
        bt.rss(torch.from_numpy(stack.astype(np.float64)), 0).numpy().astype(np.float32)
    )
    return ReconResult(
        rss,
        series_index=SERIES["rss"],
        attributes={**attributes, "SeriesDescriptionAdditional": "_RSS"},
    )


def synthstrip_weights() -> str | None:
    """Return the SynthStrip weights: ``FASTQSM_SYNTHSTRIP_WEIGHTS``, else :data:`SYNTHSTRIP_WEIGHTS` in the site library, else in the environment's prefix, where it is there."""
    named = os.environ.get("FASTQSM_SYNTHSTRIP_WEIGHTS")
    if named:
        return named
    library = _site_packages.directory()
    roots = []
    if library is not None:
        roots.append(library)
    roots.append(Path(sys.prefix))
    for root in roots:
        shipped = root / SYNTHSTRIP_WEIGHTS
        if shipped.is_file():
            return str(shipped)
    return None


def _own_readouts(volume: _WaveVolume, echoes: list[int]) -> tuple[Any, Any]:
    """Return each echo's ``(z, y)`` lines ``(echoes, lines, 2)``, padded with trailing ``-1``, and its samples ``(echoes, coils, lines, readout)``, zero in the padding; the samples are taken from ``volume``."""
    import torch

    most = max(len(volume.lines[e]) for e in echoes)
    first = volume.samples[echoes[0]]
    positions = torch.full((len(echoes), most, 2), -1, dtype=torch.int64)
    samples = torch.zeros(
        (len(echoes), first.shape[0], most, first.shape[-1]), dtype=torch.complex64
    )
    for i, e in enumerate(echoes):
        n = len(volume.lines[e])
        positions[i, :n] = torch.from_numpy(np.asarray(volume.lines[e]))
        samples[i, :, :n] = torch.as_tensor(volume.samples.pop(e))
    return positions, samples


class _WaveVolume:
    """Sampled readouts of one wave-CAIPI volume's echoes while they arrive."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape
        self.maps: Any = None
        self.psf: Any = None
        self.lines: dict[int, np.ndarray] = {}
        self.readouts: dict[int, np.ndarray] = {}
        self.samples: dict[int, np.ndarray] = {}
        self.units: dict[int, tuple[Any, ReconData]] = {}


def _on_grid(
    samples: Any, lines: np.ndarray, readouts: np.ndarray, shape: tuple[int, ...]
) -> tuple[Any, Any]:
    """Return readouts ``(echoes, coils, lines, readout)`` placed on the ``(echoes, coils, z, y, readout)`` grid of ``shape``, and their ``(z, y, readout)`` sampling pattern."""
    import torch

    grid = torch.zeros(
        (*samples.shape[:2], *shape[:2], samples.shape[-1]), dtype=torch.complex64
    )
    z, y = torch.from_numpy(lines[:, 0]), torch.from_numpy(lines[:, 1])
    grid[:, :, z, y] = samples
    pattern = torch.zeros((*shape[:2], samples.shape[-1]), dtype=torch.complex64)
    pattern[z, y] = torch.from_numpy(readouts).to(torch.complex64)
    return grid, pattern


def _position(data: ReconData) -> tuple[int, int, int, int]:
    """Return the slice, cardiac phase, set and repetition of the unit, which its echoes share."""
    idx = data.data.reference.idx
    return (int(idx.slice), int(idx.phase), int(idx.set), int(idx.repetition))


def _echo_times(header: Any) -> list[float]:
    """Return the header's echo times, in s, ascending."""
    parameters = getattr(header, "sequenceParameters", None)
    te = getattr(parameters, "TE", None) or []
    return sorted(float(value) * 1e-3 for value in te)


def _anatomy(header: Any) -> str:
    value = user_parameter(header, "QsmAnatomy", None)
    if value is None:
        return ANATOMIES[0]
    index = int(float(value))
    if not 0 <= index < len(ANATOMIES):
        raise ValueError(
            f"QsmAnatomy {value!r} is not one of 0 to {len(ANATOMIES) - 1}"
        )
    return ANATOMIES[index]


def _b0(header: Any) -> float:
    return float(header.experimentalConditions.H1resonanceFrequency_Hz) / GAMMA_HZ_T


def _voxel_size(header: Any) -> tuple[float, float, float]:
    space = header.encoding[0].reconSpace
    fov, matrix = space.fieldOfView_mm, space.matrixSize
    return (
        float(fov.x) / int(matrix.x),
        float(fov.y) / int(matrix.y),
        float(fov.z) / max(int(matrix.z), 1),
    )


def _t2star_ms(magnitude: np.ndarray, phase: np.ndarray, te: list[float]) -> np.ndarray:
    """Return T2* in ms over the object fast-qsm finds from the magnitude, 0 elsewhere and where R2* < :data:`R2STAR_FLOOR`."""
    import bartorch as bt
    import fastqsm
    import torch
    from fastqsm.lab.compartments import object_mask
    from fastqsm.lab.fieldfit import core_fit_field, echo_difference

    rss = bt.rss(torch.from_numpy(magnitude.astype(np.float64)), 0).real.numpy()
    obj = torch.from_numpy(object_mask(rss))
    mag, pha = torch.from_numpy(magnitude), torch.from_numpy(phase)
    dphi = fastqsm.unwrap(echo_difference(mag[:2], pha[:2]), mag[0], obj)
    fit = core_fit_field(mag, pha, dphi, te, mag.device)
    r2 = torch.as_tensor(fit.r2star).float()
    keep = (r2 >= R2STAR_FLOOR) & obj
    t2 = torch.where(keep, 1e3 / r2.clamp_min(R2STAR_FLOOR), torch.zeros_like(r2))
    return t2.numpy()


PLUGIN = QsmRecon()
