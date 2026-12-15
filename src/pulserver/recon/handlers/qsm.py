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
from .pics import IMAGINARY_SERIES, MAGNITUDE_SERIES, REAL_SERIES, PicsRecon
from .pics_wave import WaveCaipi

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

#: Sign of the phase against the frequency in the images of this
#: reconstruction: 1 when it grows with frequency (fast-qsm's convention).
#: The paramagnetic Gd vials of a phantom map positive when it is right.
PHASE_SIGN = 1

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
      :data:`SWI_TE_3T` scaled to B0;
    - body: QSM by mask-free TFI (``anatomy="body"``) and SWI as for the brain.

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

    Each echo is Fermi filtered and corrected for gradient nonlinearity as a
    complex image, and its magnitude series alone is divided by the receive
    field (:class:`~pulserver.recon.Corrections`). The maps are made from the
    real and imaginary series, which the receive field does not divide, so
    the phase, the masks and the weights are those of the echoes as
    reconstructed.

    Parameters
    ----------
    **kwargs
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._echoes: dict[tuple[int, ...], dict[int, tuple[np.ndarray, Any]]] = {}

    def spawn(self) -> QsmRecon:
        clone = super().spawn()
        clone._echoes = {}
        return clone

    def recon(
        self, context: ReconContext, branch: str, data: ReconData
    ) -> list[ReconResult] | ReconResult | None:
        result = super().recon(context, branch, data)
        if not isinstance(result, list):
            return result
        parts = {}
        for part in result:
            parts[part.series_index] = part
        te = _echo_times(context.header)
        if len(te) < 2 or REAL_SERIES not in parts or IMAGINARY_SERIES not in parts:
            magnitudes_only = []
            for part in result:
                if part.series_index not in (REAL_SERIES, IMAGINARY_SERIES):
                    magnitudes_only.append(part)
            return magnitudes_only
        real = np.asarray(parts[REAL_SERIES].data)
        imaginary = np.asarray(parts[IMAGINARY_SERIES].data)
        image = real + 1j * imaginary
        idx = data.data.reference.idx
        echo = int(idx.contrast)
        position = (int(idx.slice), int(idx.phase), int(idx.set), int(idx.repetition))
        held = self._echoes.setdefault(position, {})
        held[echo] = (image.astype(np.complex64), parts.get(MAGNITUDE_SERIES))
        if len(held) < len(te):
            return []
        del self._echoes[position]
        order = sorted(held)
        echoes = np.stack([held[e][0] for e in order])
        corrected = [held[e][1] for e in order]
        magnitudes = corrected
        if None in corrected:
            magnitudes = None
        return self.maps(context, data, echoes, te, magnitudes)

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
        xyz = np.ascontiguousarray(np.transpose(echoes, (0, 3, 2, 1)))
        magnitude = np.abs(xyz).astype(np.float32)
        phase = (np.angle(xyz) * PHASE_SIGN).astype(np.float32)
        device = context.device
        if not device:
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"

        def back(volume: Any) -> np.ndarray:
            array = volume
            if hasattr(volume, "detach"):
                array = volume.detach().cpu().numpy()
            array = np.asarray(array, np.float32)
            return np.ascontiguousarray(np.transpose(array, (2, 1, 0)))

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
        if anatomy != "phantom":
            swi_echo = xyz[nearest]
            if PHASE_SIGN != 1:
                swi_echo = np.conj(swi_echo)
            sw = swi(swi_echo, voxel)
            out.append(result("swi", sw.mip, "SWI_MINIP"))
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
    attributes["SeriesDescriptionAdditional"] = "_RSS"
    return ReconResult(rss, series_index=SERIES["rss"], attributes=attributes)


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
    """Return T2* in ms over the object fast-qsm finds from the magnitude, 0 elsewhere and where R2* <= 0."""
    import bartorch as bt
    import fastqsm
    import torch
    from fastqsm.lab.compartments import object_mask
    from fastqsm.lab.fieldfit import core_fit_field, echo_difference

    rss = bt.rss(torch.from_numpy(magnitude.astype(np.float64)), 0).numpy()
    obj = torch.from_numpy(object_mask(rss))
    mag = torch.from_numpy(magnitude)
    pha = torch.from_numpy(phase)
    dphi = fastqsm.unwrap(echo_difference(mag[:2], pha[:2]), mag[0], obj)
    fit = core_fit_field(mag, pha, dphi, te, mag.device)
    r2 = torch.as_tensor(fit.r2star).float()
    positive = (r2 > 0) & obj
    t2 = torch.where(positive, 1e3 / r2.clamp_min(1e-6), torch.zeros_like(r2))
    return t2.numpy()


PLUGIN = QsmRecon()
