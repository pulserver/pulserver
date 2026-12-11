"""Cartesian parallel-imaging compressed-sensing reconstruction with bartorch, as ``bart nlinv`` and ``bart pics``, partial Fourier solved for a real image times its phase."""

from __future__ import annotations

__all__ = ["PLUGIN", "PicsRecon"]

import logging
import math
from typing import Any

import numpy as np

from ...mrd._acquisitions import AcquisitionFlag
from ...mrd._images import center_crop
from .._buffers import ReconBuffer, ReconData
from .._calibration import CoilCompression, MissingCalibration, _id, coil_maps
from .._correct import RECEIVE_FIELDS, Corrections
from ..gadgets import (
    AsymmetricEcho,
    CompressChannels,
    Prewhiten,
    RemoveReadoutOversampling,
)
from ..plugin import ReconContext, ReconPlugin, ReconResult

#: Fewest points along an axis that BART's wavelet, ``dau2`` as
#: :class:`bartorch.priors.Wavelet` takes it by default, decomposes: the
#: coarsest scale of a shorter axis is never reached, and the random shift of
#: each iteration reaches four points, so on an axis of four the process dies.
WAVELET_MIN_POINTS = 5

#: Lines of every encoded axis, around the k-space centre, the coil maps are
#: fitted to, as :func:`bartorch.apps.nlinv_maps` takes them. Maps fitted to
#: 24 lines left a ghost at half the field of view of a scan undersampled by
#: 2 along its partitions, about 5 % of the object; at 48 it is as faint as
#: GRAPPA leaves it.
CALIBRATION_LINES = 48

#: Gauss-Newton step of :func:`nlinv_estimate` after which the phase poles the
#: maps share are detected and moved into the image, once: two of BART's eight
#: steps remain to refine the maps around them.
PHASE_POLE_STEP = 6

#: Virtual channels the receive channels are compressed to before the maps
#: and the solve (:class:`~pulserver.recon.CompressChannels`).
VIRTUAL_COILS = 6

#: Least Tikhonov weight of a conjugate-gradient SENSE solve, on data scaled
#: as ``pics`` scales them. Lines a unit leaves out, such as the ends of a
#: partial-Fourier phase encode, make the normal operator singular, and in
#: single precision the iterate grows without bound along them.
CG_MIN_L2 = 1e-6

#: The FISTA step of :func:`pics_image`, divided by the largest eigenvalue of
#: the normal operator where that is given (bartorch's default step).
FISTA_STEP = 0.95

#: How a segmented slab is encoded in its shot poses. ``"nufft"``: each
#: shot's lines turned in k-space (:func:`bartorch.tools.rigid_encoding`),
#: which turns the coil sensitivities with the object. ``"shear"``: the
#: object turned and shifted in image space inside fixed coils by Fourier
#: shears (:func:`bartorch.tools.shot_sense`), each shot read on its own
#: Cartesian lines; the at-rest part is built once per series.
POSED_ENCODING = "shear"

#: Under ``POSED_ENCODING = "shear"``, ``None`` keeps the maps as given, at
#: rest; ``"coil0"`` takes the phase of the first coil's sensitivity out of
#: the maps and moves it with the object (``shot_sense(moving_phase=maps[0])``),
#: which a joint fit of an object turning in fixed coils reads as about a
#: third less turn.
POSED_MOVING_PHASE = None

#: Least Tikhonov weight of the real-image conjugate-gradient solve, on data
#: scaled as ``pics`` scales them. Two partial-Fourier axes leave out k-space
#: whose conjugate is not sampled either, and without a weight the solve
#: grows it without bound.
REAL_SOLVE_MIN_L2 = 1e-4

#: Bytes of device memory the coil slabs of a SENSE encoding may take at
#: once, and the bytes a coil of one grid point takes in them
#: (:func:`sense_coil_batch`). A slab of every coil runs the FFTs of all
#: coils in one launch; a 3D volume at laminar resolution takes fewer coils
#: per slab to stay within a 16 GB card.
SENSE_SLAB_BYTES = 2 << 30
SENSE_BYTES_PER_POINT = 32

#: Standard deviation, in lines, of the in-plane Gaussian k-space window that
#: smooths that phase. At 7T the off-resonance phase near the sinuses wraps
#: within a few voxels by a BOLD echo time; a wavelet prior on that complex
#: image turns each wrap into a ring.
PHASE_SMOOTHING_LINES = 8.0

#: ``series_index`` of the magnitude, real and imaginary images.
MAGNITUDE_SERIES, REAL_SERIES, IMAGINARY_SERIES = 0, 1, 2

_log = logging.getLogger("pulserver.recon")


class PicsRecon(ReconPlugin):
    """Image of each slice, contrast, cardiac phase, set and repetition of a Cartesian scan, a ``pics`` solve made as each closes.

    Readouts are placed by their encoding counters, so phase encodes,
    partitions and averages may arrive in any order. An image is made once
    ``LAST_IN_SLICE`` has arrived for each average of a slice, contrast,
    cardiac phase, set and repetition, its averages summed, and at the end of a
    measurement for any that never closed.

    Each readout is whitened with the noise measurement of the stream
    (:class:`~pulserver.recon.Prewhiten`), compressed to ``virtual_coils``
    virtual channels by a basis from the calibration readouts that lead the
    scan (:class:`~pulserver.recon.CompressChannels`), completed to a full echo
    (:class:`~pulserver.recon.AsymmetricEcho`), has its readout oversampling
    removed (:class:`~pulserver.recon.RemoveReadoutOversampling`) and is placed
    by its echo along the readout and by the offset of its lines from the
    k-space centre, so the k-space is at the reconstruction matrix when its
    slice closes. Noise readouts are consumed by the whitening;
    phase-correction readouts are rejected.

    The buffers of a scan of many contrasts, which are open together, so
    hold ``virtual_coils`` channels each. A scan whose calibration readouts
    do not lead is compressed a unit at a time instead, as the unit closes
    and before its maps are estimated and its image solved
    (:func:`compressed`).

    The coil sensitivities are those of :func:`~pulserver.recon.coil_maps`
    with :func:`nlinv_estimate` as the estimate: from the unit's calibration
    readouts, else the maps stored for its slice, else the exam's. A unit for
    which none of these has maps takes them from the low-resolution centre of
    the k-space of the first such unit of its slice and set (``bart nlinv -m 1
    --phase-pole PHASE_POLE_STEP``), fitted once and kept for the rest of the
    stream (:meth:`~pulserver.recon.ReconContext.memoized`), with unit
    sensitivity for one coil. A unit that holds calibration readouts and no
    imaging readouts makes no image; its maps are stored for the later units
    of its slice. The image minimises
    ``|P F S x - y|^2 + lambda |W x|_1`` over the maps (``bart pics -R W``),
    ``W`` the wavelet transform over the encoded axes of at least
    ``WAVELET_MIN_POINTS`` points. An encoded axis is partial Fourier where
    the lines missing at one end outnumber the widest gap between sampled
    lines. A unit with such an axis is solved again for a real image times
    the phase of its first solve over the k-space sampled on both sides of
    the centre (:func:`bartorch.apps.partial_fourier_phase`), the maps
    carrying the phase (:func:`pics_image` with ``phase``), so the k-space it
    leaves unsampled is the conjugate of what it samples. bartorch is
    imported when the first unit is reconstructed.

    The magnitude image is series ``MAGNITUDE_SERIES``. A scan of more than
    one contrast, such as a multi-echo gradient echo, also sends the real and
    imaginary parts of each image as series ``REAL_SERIES`` and
    ``IMAGINARY_SERIES``; where an axis is partial Fourier their phase is
    that symmetric phase.

    The k-space, the maps and the vectors of the solve stay on the host. The
    encoding is built on ``context.device`` and brings them over a coil at a
    time as it applies (:func:`bartorch.linop.CartesianSense`), so between
    applications the device holds the operator alone.

    A unit of a non-Cartesian encoding space is a wave-CAIPI volume, which the
    proxy makes of readouts whose k-space moves along the phase encodes:
    reconstructed by :meth:`wave_image`, with the readout oversampling the
    wave spreads the image into.

    Each complex image the solve returns, before its magnitude is taken, is
    Fermi filtered in k-space over its encoded axes, then corrected for
    gradient nonlinearity, and its magnitude divided by the receive field
    (:class:`~pulserver.recon.Corrections`).

    Parameters
    ----------
    wavelet : float, default=0.005
        ``lambda``, relative to the data scaling ``pics`` estimates.
    iterations : int, default=30
        Iterations of the solve.
    virtual_coils : int | None, default=VIRTUAL_COILS
        Receive channels beyond this many are compressed to it; ``None``
        keeps every channel.
    kspace_filter, gradient_unwarp, intensity_correction : bool, default=True
        The corrections of :class:`~pulserver.recon.Corrections` made where
        the header states no recon parameter for them.
    """

    #: The corrections of the stream, made when it starts; ``None`` before.
    corrections: Corrections | None = None

    def __init__(
        self,
        wavelet: float = 0.005,
        iterations: int = 30,
        virtual_coils: int | None = VIRTUAL_COILS,
        *,
        kspace_filter: bool = True,
        gradient_unwarp: bool = True,
        intensity_correction: bool = True,
    ) -> None:
        super().__init__(
            triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE},
            axes=("average",),
            reject_flags=AcquisitionFlag.IS_PHASECORR_DATA,
        )
        compression = (
            () if virtual_coils is None else (CompressChannels(virtual_coils),)
        )
        self.gadgets = (
            Prewhiten(),
            *compression,
            AsymmetricEcho(),
            RemoveReadoutOversampling(),
        )
        self.wavelet = wavelet
        self.iterations = iterations
        self.virtual_coils = virtual_coils
        self.kspace_filter = kspace_filter
        self.gradient_unwarp = gradient_unwarp
        self.intensity_correction = intensity_correction

    def startup(self, context: ReconContext) -> None:
        super().startup(context)
        self._calibration_logged: set[str] = set()
        self.corrections = Corrections(
            context.header,
            kspace_filter=self.kspace_filter,
            gradient_unwarp=self.gradient_unwarp,
            intensity_correction=self.intensity_correction,
        )

    def recon(
        self, context: ReconContext, branch: str, data: ReconData
    ) -> ReconResult | None:
        del branch
        unit = self.unit_image(context, data)
        if unit is None:
            return None
        buffer, data, image = unit
        return self.unit_results(context, data, buffer, image)

    def unit_results(
        self,
        context: ReconContext,
        data: ReconData,
        buffer: ReconBuffer,
        image: np.ndarray,
    ) -> ReconResult | list[ReconResult]:
        """Return the series of the unit's image as :meth:`unit_image` makes it: corrected for gradient nonlinearity, its magnitude, and with more than one contrast its real and imaginary parts, the magnitude alone divided by the receive field."""
        corrections = self.corrections
        history = ["PULSERVER", "PYTHON", "PICS"]
        if corrections is not None:
            image = corrections.unwarped(image, context, data)
            history += corrections.applied()
        attributes = {"ImageProcessingHistory": history}
        results = [ReconResult(np.abs(image), attributes=attributes)]
        if np.iscomplexobj(image) and self._contrasts_are_images(context, buffer):
            results += [
                ReconResult(
                    np.real(image),
                    series_index=REAL_SERIES,
                    image_type="real",
                    attributes=attributes,
                ),
                ReconResult(
                    np.imag(image),
                    series_index=IMAGINARY_SERIES,
                    image_type="imaginary",
                    attributes=attributes,
                ),
            ]
        if corrections is not None:
            if corrections.intensity is not None:
                _prescribe_exam_field(context, data, corrections.intensity)
            results = corrections.intensity_corrected(results, data)
        return results if len(results) > 1 else results[0]

    def unit_image(
        self, context: ReconContext, data: ReconData
    ) -> tuple[ReconBuffer, ReconData, np.ndarray] | None:
        """Return the unit's buffer, its data and its image before the image corrections; ``None`` without a buffer.

        The data are compressed to the virtual coils, and a unit holding only
        calibration readouts stores their coil sensitivities and has no image.
        The image is Fermi filtered where the corrections say so, as
        :meth:`image` filters it; gradient nonlinearity and the receive field
        are left to :meth:`recon`.
        """
        data = compressed(context, data, self.virtual_coils)
        if data.data is None and data.ref is not None:
            coil_maps(context, data, estimate=nlinv_estimate)
        buffer = data.data
        if buffer is None:
            return None
        if buffer.space.cartesian:
            image = self.image(averaged(buffer), buffer.image_shape, context, data)
        else:
            image = self.wave_image(context, data)
        return buffer, data, image

    def _contrasts_are_images(self, context: ReconContext, buffer: ReconBuffer) -> bool:
        """Return whether the encoding space of ``buffer`` states more than one contrast, each its own image."""
        if "contrast" in self.merge:
            return False
        encodings = getattr(context.header, "encoding", None) or ()
        index = buffer.space.index
        if index >= len(encodings):
            return False
        limits = getattr(encodings[index], "encodingLimits", None)
        contrast = getattr(limits, "contrast", None)
        return int(getattr(contrast, "maximum", 0) or 0) > 0

    def image(
        self,
        kspace: np.ndarray,
        shape: tuple[int, ...],
        context: ReconContext,
        data: ReconData,
    ) -> np.ndarray:
        """Return the complex image of ``(coils, [partitions,] phase encodes, readout)`` k-space, cropped to ``shape``.

        Fermi filtered over its axes of more than one point where the
        stream's :attr:`corrections` say so.
        """
        import torch
        from bartorch import apps

        volume = kspace if kspace.ndim == 4 else kspace[:, None]
        volume = torch.from_numpy(np.ascontiguousarray(volume, dtype=np.complex64))
        maps = self.unit_maps(context, data, volume)
        sampled = volume.abs().sum(dim=0) > 0
        image = pics_image(
            volume, maps, sampled, self.wavelet, self.iterations, context.device
        )
        if partial_fourier_axes(sampled.numpy()):
            phase = apps.partial_fourier_phase(image, sampled)
            image = pics_image(
                volume,
                maps,
                sampled,
                self.wavelet,
                self.iterations,
                context.device,
                x0=(image * phase.conj()).real.to(image.dtype),
                phase=phase,
            )
        image = image.numpy()
        if kspace.ndim == 3:
            image = image[0]
        return self._filtered(np.array(center_crop(image, shape[-image.ndim :])))

    def unit_maps(self, context: ReconContext, data: ReconData, volume: Any) -> Any:
        """Return the coil sensitivities of the unit, ``(coils, z, y, x)`` as ``volume``: the calibrated maps of :func:`~pulserver.recon.coil_maps`, else those fitted to the centre of the first unit of its slice and set."""
        try:
            return coil_maps(context, data, estimate=nlinv_estimate).reshape(
                volume.shape
            )
        except MissingCalibration as missing:
            reason = missing
            return context.memoized(
                (
                    "pics own maps",
                    int(data.counters.get("slice", 0)),
                    int(data.counters.get("set", 0)),
                    _id(context.noise),
                    _id(context.coil_compression),
                    tuple(volume.shape),
                ),
                lambda: self._own_maps(context, data, reason, volume),
            )

    def _own_maps(
        self,
        context: ReconContext,
        data: ReconData,
        missing: MissingCalibration,
        volume: Any,
    ) -> Any:
        """Return the maps fitted to the k-space centre of the first unit of a slice and set, which its later units reuse."""
        self._self_calibrated(context, data, missing)
        return nlinv_estimate(volume)

    def _self_calibrated(
        self, context: ReconContext, data: ReconData, missing: MissingCalibration
    ) -> None:
        """Log that a unit's maps are fitted to its own k-space centre, and why.

        At ``WARNING`` where the stream stored maps for the unit's slice that
        do not serve it, such as a calibration on another grid, else at
        ``INFO``; a reason already logged in the stream is logged at ``DEBUG``.
        """
        location = int(data.counters.get("slice", 0))
        reason = str(missing).replace(":\n  ", ": ").replace("\n  ", "; ")
        logged = self._calibration_logged
        if reason in logged:
            level = logging.DEBUG
        elif location in context.coil_maps:
            level = logging.WARNING
        else:
            level = logging.INFO
        logged.add(reason)
        _log.log(
            level,
            "slice %d, set %d: coil sensitivities fitted to the unit's own k-space "
            "centre, which unfolds no undersampling, since %s",
            location,
            int(data.counters.get("set", 0)),
            reason,
        )

    def _filtered(
        self, image: np.ndarray, axes: tuple[int, ...] | None = None
    ) -> np.ndarray:
        if self.corrections is None:
            return image
        return self.corrections.filtered(image, axes)

    def wave_image(self, context: ReconContext, data: ReconData) -> np.ndarray:
        """Return the complex image ``(partitions, phase encodes, readout)`` of a wave-CAIPI volume.

        The wave-encoded readouts are ``data.data`` and the wave-free
        readouts of the calibration region ``data.ref``, both of one
        non-Cartesian encoding space whose ``LIN`` and ``PAR`` counters are
        their lines on the grid of the reconstruction matrix, the k-space
        centre at ``n // 2``, and whose readouts keep their samples and
        oversampling in acquisition order.

        The wave is the k-space trajectory along the phase encodes, in 1/m as
        the proxy stamps it, of a wave-encoded readout less that of the
        wave-free readout of its line. Its gradient scale and delay are fitted
        to the calibration region (:func:`bartorch.linop.wave_calibrate`), the
        point-spread function made from it with them
        (:func:`bartorch.linop.wave_psf`), and the image minimises
        ``|P F_yz Psi F_x S x - y|^2 + lambda |W x|_1``, ``Psi`` the
        point-spread function (:func:`bartorch.linop.WaveSense`), over the maps
        :func:`nlinv_estimate` estimates from the calibration region, cropped
        to the readout field of view, and Fermi filtered as :meth:`image` is.

        Raises
        ------
        ValueError
            If the unit is not one volume of wave-encoded and wave-free
            readouts, or no line was acquired both with and without the wave.
        """
        import torch
        from bartorch import linop, optim, priors

        shape, wave, maps, psf = self.wave_operands(data)
        readout = wave.shape[-1]
        lines, readouts, samples = (
            _sampled_readouts(data.data) if data.data.compact else (None,) * 3
        )
        if samples is not None and readouts.all():
            del wave
            sampling = {"positions": torch.from_numpy(lines)}
            measured = torch.from_numpy(samples)
        else:
            sampling = {"pattern": _complex(np.abs(wave).sum(axis=0) > 0)}
            measured = _complex(wave)
            del wave
        encoding = linop.WaveSense(
            maps,
            shape,
            readout,
            centred=True,
            psf=psf,
            device=context.device,
            **sampling,
        )
        scaling = optim.data_scaling(measured, A=encoding)
        solve = optim.FISTA(
            priors.Wavelet(wavelet_axes(shape, (-1, -2, -3)), self.wavelet),
            maxiter=self.iterations,
        )
        image = scaling * solve(measured * (1.0 / scaling), encoding)
        return self._filtered(image.numpy())

    def wave_operands(
        self, data: ReconData
    ) -> tuple[tuple[int, ...], np.ndarray, Any, Any]:
        """Return the image shape, the wave-encoded k-space ``(coils, z, y, readout)``, the maps and the point-spread function of a wave-CAIPI unit, as :meth:`wave_image` solves it.

        Raises
        ------
        ValueError
            As :meth:`wave_image`.
        """
        from bartorch import linop

        buffer, ref = data.data, data.ref
        volume = ("coil", "partition", "phase_encode", "readout")
        if (
            ref is None
            or buffer.trajectory is None
            or {buffer.axes, ref.axes} != {volume}
        ):
            raise ValueError(
                f"pics reconstructs a non-Cartesian encoding space as one wave-CAIPI "
                f"volume {volume} of wave-encoded readouts with their trajectory and "
                f"wave-free calibration readouts; encoding space {buffer.space.index} "
                f"holds {buffer.axes}"
                + ("" if ref is not None else " and no calibration readouts")
            )
        shape = buffer.image_shape
        fov = buffer.space.recon_fov[:2]
        wave, reference = _volume(buffer, shape), _volume(ref, shape)
        k = _wave_trajectory(buffer, ref)
        scale, delay = linop.wave_calibrate(reference, wave, k, fov)
        psf = linop.wave_psf(k, shape, fov, scale=scale, delay=delay, centred=True)
        maps = center_crop(nlinv_estimate(_complex(reference)), shape[-1:])
        return shape, wave, maps.contiguous(), _complex(psf.numpy())


PLUGIN = PicsRecon()


def _prescribe_exam_field(context: ReconContext, data: ReconData, intensity) -> None:
    """Hand the receive field an earlier calibration of the exam measured in the unit's slice to the intensity correction."""
    fields = context.exam.get(RECEIVE_FIELDS)
    if fields is None:
        return
    field = fields.on(context, data)
    if field is not None:
        intensity.prescribe(int(data.counters.get("slice", 0)), field)


def nlinv_estimate(
    kspace: Any,
    traj: Any = None,
    shape: tuple[int, ...] | None = None,
    *,
    sobolev: float | None = None,
    phase_pole: bool = True,
) -> Any:
    """Return the coil maps :func:`bartorch.apps.nlinv_maps` fits to ``kspace``, with phase-pole correction unless ``phase_pole`` is false.

    ``bart nlinv -m 1 --phase-pole PHASE_POLE_STEP`` on a calibration grid of
    ``CALIBRATION_LINES`` points an axis, capped at the axis: the central
    lines of Cartesian k-space, or the samples of a trajectory within half
    that of the centre, the maps of which are on ``shape``. After Gauss-Newton
    step ``PHASE_POLE_STEP`` the phase poles the maps share are moved into the
    image, where they would otherwise drive every coil's sensitivity towards
    zero and leave a dark spot in the image. BART refuses the detection on a
    grid with an axis no longer than a twentieth of its longest, rounded up;
    k-space whose calibration grid has such an axis, a slab of 3 partitions
    or fewer on a matrix of 48 or more, is fitted without it. ``sobolev`` is
    the Sobolev weight of the maps on the calibration grid
    (:func:`bartorch.apps.nlinv_maps`); ``None`` for BART's.
    """
    from bartorch import apps

    image = kspace.shape[1:] if traj is None else (shape or ())
    grid = [min(CALIBRATION_LINES, n) for n in image if n > 1]
    detectable = phase_pole and (not grid or min(grid) > math.ceil(max(grid) / 20))
    return apps.nlinv_maps(
        kspace,
        traj,
        size=CALIBRATION_LINES,
        radius=CALIBRATION_LINES / 2,
        shape=shape,
        phase_pole=PHASE_POLE_STEP if detectable else None,
        **({} if sobolev is None else {"sobolev": sobolev}),
    )


def compressed(
    context: ReconContext,
    data: ReconData,
    virtual_coils: int | None,
    *,
    by_slice: bool = True,
) -> ReconData:
    """Return ``data`` with its receive channels compressed to ``virtual_coils`` (:class:`~pulserver.recon.CoilCompression`, ``by_slice`` as there).

    ``data`` is returned as it is when it holds no more channels than that, or
    ``virtual_coils`` is ``None``.
    """
    buffer = data.data if data.data is not None else data.ref
    if virtual_coils is None or buffer is None or buffer.coils <= virtual_coils:
        return data
    return CoilCompression(virtual_coils, by_slice=by_slice)(context, data)


def pics_image(
    kspace: Any,
    maps: Any,
    sampled: Any,
    wavelet: float,
    iterations: int,
    device: str | None,
    x0: Any = None,
    phase: Any = None,
    l2: float = 0.0,
    shots: Any = None,
    motion: Any = None,
    eigen: float | None = None,
    smooth: Any = None,
    planes: bool = False,
) -> Any:
    """Return the complex image ``(z, y, x)`` of ``bart pics -S -R W`` over host k-space ``(coils, z, y, x)``.

    The solve of :func:`bartorch.apps.pics` on a grid: ``sampled``, the
    ``(z, y, x)`` lines placed, as its pattern, the scaling estimated from the
    fully sampled centre, or from the adjoint image where k-space has none,
    such as an accelerated EPI whose calibration is a unit of its own
    (:func:`bartorch.optim.data_scaling`), and FISTA over the wavelet term of
    weight
    ``wavelet`` along the axes of at least ``WAVELET_MIN_POINTS`` points. A
    volume of one partition is solved as a plane. The iteration, its
    proximal steps included, runs on ``device``; ``None`` is the host. FISTA
    starts from the image ``x0``, ``(z, y, x)``, when one is given, and from
    zero otherwise. The image is returned on the device of ``kspace``.

    With ``phase``, a unit-magnitude ``(z, y, x)`` image, the image is that
    phase times a real image ``m``, and the encoding is that of ``m``: the
    maps carry the phase and the unknown is real (``linop.Real``), so the
    k-space a partial-Fourier axis leaves unsampled is the conjugate of what
    it samples. ``x0`` is then the start of ``m``. With ``wavelet`` 0 the
    solve is conjugate gradients with Tikhonov weight ``l2``, at least
    ``REAL_SOLVE_MIN_L2`` with ``phase``.

    With ``shots``, the ``(masks, phases)`` of a segmented unit, each shot's
    lines are encoded from the image times that shot's phase
    (:func:`bartorch.tools.shot_encoding`), so the phase that changes from shot to shot does
    not alias the image; with ``phase`` as well, shot ``s`` sees ``phase``
    times its own.

    With ``motion``, the ``(masks, voxel_size, rotations, shifts)`` of a
    segmented 3D unit, each shot's lines are encoded from the image in that
    shot's rigid pose (:func:`bartorch.tools.rigid_encoding`).

    With ``smooth``, a unit-magnitude ``(z, y, x)`` image, the unknown is the
    image over that phase: the encoding is that of the image times
    ``smooth`` (the maps times it, or with a shot SENSE base, a phase that
    moves with the object), and the image returned is the unknown, not
    multiplied back.

    With ``eigen``, the largest eigenvalue of the encoding's normal operator
    (:func:`pics_eigen`), the FISTA step is ``FISTA_STEP / eigen`` instead
    of ``FISTA_STEP``.

    With ``planes``, the ``z`` entries are separate planes, as the bands of
    a multiband unit, and the wavelet runs along ``y`` and ``x`` only.
    """
    import bartorch
    import torch
    from bartorch import optim, priors

    grid = tuple(kspace.shape[2:] if kspace.shape[1] == 1 else kspace.shape[1:])
    measured = kspace * sampled
    shifted = bartorch.fftmod(measured, axes=(-1, -2, -3), inverse=True)
    encoding = pics_encoding(
        kspace, maps, sampled, device, phase, shots, motion, smooth
    )
    on = torch.device(device) if device is not None else kspace.device
    scaling = optim.data_scaling(shifted) or optim.data_scaling(
        shifted.reshape(kspace.shape[0], *grid).to(on), A=encoding
    )
    scaling = scaling or 1.0
    if wavelet > 0:
        axes = wavelet_axes(
            grid, (-1, -2) if planes else tuple(range(-1, -len(grid) - 1, -1))
        )
        step = FISTA_STEP if eigen is None else FISTA_STEP / float(eigen)
        solve = optim.FISTA(
            priors.Wavelet(axes, wavelet), step=step, maxiter=iterations
        )
    elif phase is not None:
        solve = optim.CG(
            lambda_=max(float(l2), REAL_SOLVE_MIN_L2), maxiter=int(iterations)
        )
    else:
        solve = optim.CG(lambda_=max(float(l2), CG_MIN_L2), maxiter=int(iterations))
    data = (measured * (1.0 / scaling)).reshape(kspace.shape[0], *grid)
    start = {} if x0 is None else {"x0": (x0 * (1.0 / scaling)).reshape(grid).to(on)}
    image = scaling * solve(data.to(on), encoding, **start)
    image = image.to(kspace.device).reshape(kspace.shape[1:])
    if phase is None:
        return image
    return image.real.to(torch.complex64) * phase.reshape(image.shape)


def _complex(array: Any) -> Any:
    """Return ``array`` as a contiguous complex64 host tensor."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.complex64))


def wave_echoes(
    waves: Any,
    maps: Any,
    psf: Any,
    shape: tuple[int, ...],
    weight: float,
    iterations: int,
    device: str | None,
    prior: str = "wavelet",
    block: int = 8,
    pattern: Any = None,
    positions: Any = None,
) -> Any:
    """Return the complex images ``(echoes, z, y, x)`` of wave-encoded host k-space solved as one wave-CAIPI ``pics``.

    The echoes are a batch of one :class:`bartorch.linop.WaveSense` over the
    maps ``(coils, z, y, x)`` and one point-spread function, scaled by the
    data scaling of the first echo. ``waves`` is either the grid ``(echoes,
    coils, z, y, readout)``, zero outside ``pattern`` ``(z, y, readout)``,
    where the first echo was when not given; or, with ``positions`` the
    ``(lines, 2)`` integer ``(z, y)`` grid indices of whole sampled readouts,
    those readouts alone, ``(echoes, coils, lines, readout)``. ``waves`` is
    divided by the scaling in place.
    FISTA runs over ``prior``: ``"wavelet"`` keeps or zeroes a coefficient in
    every echo together (:class:`bartorch.priors.Wavelet` with ``joint_axes``
    the echo axis), of weight :func:`joint_weight` of ``weight``; ``"llr"`` penalises the nuclear norm of each
    ``block``-edge spatial block's echo matrix
    (:class:`bartorch.priors.LocallyLowRank`). The iteration runs on
    ``device``; ``None`` is the host. The images are returned on the host.

    Raises
    ------
    ValueError
        If ``prior`` is neither ``"wavelet"`` nor ``"llr"``.
    """
    import torch
    from bartorch import linop, optim, priors

    echoes = int(waves.shape[0])
    spatial = (-1, -2, -3)
    if prior == "wavelet":
        term = priors.Wavelet(
            wavelet_axes(shape, spatial),
            joint_weight(weight, echoes),
            joint_axes=(-4,),
        )
    elif prior == "llr":
        term = priors.LocallyLowRank(spatial, weight, joint_axes=(-4,), block=block)
    else:
        raise ValueError(f"wave_echoes takes prior 'wavelet' or 'llr', not {prior!r}")
    if positions is not None:
        sampling = {"positions": torch.as_tensor(positions, dtype=torch.int64)}
    else:
        if pattern is None:
            pattern = waves[0].abs().sum(dim=0) > 0
        sampling = {"pattern": torch.as_tensor(pattern).to(torch.complex64)}
    readout = int(waves.shape[-1])
    first = linop.WaveSense(
        maps, shape, readout, centred=True, psf=psf, device=device, **sampling
    )
    scaling = optim.data_scaling(waves[0], A=first) or 1.0
    del first
    encoding = linop.WaveSense(
        maps,
        (echoes, *shape),
        readout,
        centred=True,
        psf=psf,
        device=device,
        **sampling,
    )
    solve = optim.FISTA(term, maxiter=iterations)
    image = solve(waves.mul_(1.0 / scaling), encoding)
    return image.mul_(scaling).to("cpu")


def joint_weight(weight: float, echoes: int) -> float:
    """Return the weight of a wavelet threshold joint over ``echoes`` that matches ``weight`` per echo.

    A joint threshold shrinks the coefficients' norm over the echoes, which
    for a coefficient equal in every echo is ``sqrt(echoes)`` times that of
    one echo; the weight scales with it, so a coefficient common to every
    echo is shrunk as each echo's solve alone would shrink it.
    """
    return float(weight) * math.sqrt(echoes)


def pics_echoes(
    kspace: Any,
    maps: Any,
    sampled: Any,
    wavelet: float,
    iterations: int,
    device: str | None,
) -> Any:
    """Return the complex images ``(echoes, z, y, x)`` of host k-space ``(echoes, coils, z, y, x)`` whose echoes sample the same ``(z, y, x)`` lines ``sampled``, solved as one ``pics``.

    The echoes are a batch of one SENSE encoding over the maps ``(coils, z,
    y, x)``, scaled by the data scaling of the first echo, and FISTA runs over
    the wavelet term along the axes of :func:`pics_image`, a coefficient
    kept or zeroed in every echo together (:class:`bartorch.priors.Wavelet`
    with ``joint_axes`` the echo axis). Its weight is :func:`joint_weight` of
    ``wavelet``. The iteration runs on ``device``; ``None`` is the host. The
    images are returned on the host.
    """
    import bartorch
    import torch
    from bartorch import linop, optim, priors

    echoes, coils = int(kspace.shape[0]), int(kspace.shape[1])
    grid = tuple(kspace.shape[3:] if kspace.shape[2] == 1 else kspace.shape[2:])
    shape = (echoes, *grid)
    on = torch.device(device) if device is not None else kspace.device
    pattern = sampled.reshape(grid).to(torch.complex64)
    measured = kspace * sampled
    scaling = optim.data_scaling(
        bartorch.fftmod(measured[0], axes=(-1, -2, -3), inverse=True)
    )
    scaling = scaling or 1.0
    encoding = linop.CartesianSense(
        maps.reshape(coils, *grid).to(on),
        shape,
        pattern=pattern.to(on),
        device=device,
        coil_batch=sense_coil_batch(coils, shape),
    )
    solve = optim.FISTA(
        priors.Wavelet(
            wavelet_axes(grid, tuple(range(-1, -len(grid) - 1, -1))),
            joint_weight(wavelet, echoes),
            joint_axes=(-len(grid) - 1,),
        ),
        step=FISTA_STEP,
        maxiter=iterations,
    )
    data = (measured * (1.0 / scaling)).reshape(echoes, coils, *grid)
    image = scaling * solve(data.to(on), encoding)
    return image.to("cpu").reshape(kspace.shape[:1] + kspace.shape[2:])


def pics_encoding(
    kspace, maps, sampled, device, phase=None, shots=None, motion=None, smooth=None
):
    """Return the encoding :func:`pics_image` solves through for these arguments: the SENSE encoding of :func:`sense_encoding` of the image times ``phase`` and ``smooth`` -- the maps times them, or with a shot SENSE base in ``motion`` its posed encoding with them as a phase that moves with the object -- the real unknown of ``linop.Real`` where ``phase`` is given, each shot's phase with ``shots`` (:func:`bartorch.tools.shot_encoding`)."""
    import torch
    from bartorch import linop, tools

    grid = tuple(kspace.shape[2:] if kspace.shape[1] == 1 else kspace.shape[1:])
    pattern = sampled.reshape(grid).to(torch.complex64)
    phases = [p.reshape(grid) for p in (phase, smooth) if p is not None]
    base = motion[4] if motion is not None and len(motion) > 4 else None
    if base is not None:
        moving = None
        for p in phases:
            moving = p if moving is None else moving * p
        if moving is not None and device is not None:
            moving = moving.to(device)
        encoding = base.posed(motion[2], motion[3], phase=moving)
    else:
        for p in phases:
            maps = maps * p.reshape(1, *maps.shape[1:])
        encoding = sense_encoding(
            maps.reshape(maps.shape[0], *grid), pattern, device, motion
        )
    if shots is not None:
        encoding = tools.shot_encoding(encoding, *shots)
    if phase is not None:
        encoding = encoding @ linop.Real(grid)
    return encoding


def pics_eigen(
    kspace, maps, sampled, device, phase=None, shots=None, motion=None, smooth=None
):
    """Return the largest eigenvalue of the normal operator of :func:`pics_encoding` (:func:`bartorch.optim.maxeigen`), the ``eigen`` of :func:`pics_image`."""
    from bartorch import optim

    encoding = pics_encoding(
        kspace, maps, sampled, device, phase, shots, motion, smooth
    )
    return float(optim.maxeigen(encoding))


def sense_encoding(maps, pattern, device, motion=None):
    """Return the SENSE encoding of ``maps`` ``(coils, *grid)`` over ``pattern``, or, with ``motion`` ``(masks, voxel_size, rotations, shifts)``, of each shot's lines in its rigid pose (:func:`bartorch.tools.rigid_encoding`), or, where ``motion`` carries a fifth item, a shot SENSE base (:func:`shot_sense_base`), that base posed (``maps`` and ``pattern`` are then the base's).

    The maps and pattern are moved to ``device`` once: an operator on a card
    given host maps copies them at every application, which on an A40 more
    than doubled a CG iteration of a 72 x 120 x 120 slab of 12 coils.
    """
    import torch
    from bartorch import linop, tools

    if device is not None:
        maps = torch.as_tensor(maps).to(device)
        pattern = torch.as_tensor(pattern).to(device)
    grid = tuple(pattern.shape)
    if motion is not None:
        masks, voxel, rotations, shifts, *base = motion
        if base and base[0] is not None:
            return base[0].posed(rotations, shifts)
        return tools.rigid_encoding(
            maps, masks, voxel, rotations, shifts, device=device
        )
    return linop.CartesianSense(
        maps,
        grid,
        pattern=pattern,
        device=device,
        coil_batch=sense_coil_batch(maps.shape[0], grid),
    )


def shot_sense_base(maps, masks, voxel, device):
    """Return the at-rest shot SENSE base of a segmented slab (:func:`bartorch.tools.shot_sense`), posed per volume: the maps on ``device``, each shot's lines and their transforms, its maps at rest, or with the first coil's phase moving with the object under ``POSED_MOVING_PHASE = "coil0"``."""
    from bartorch import tools

    moving = maps[0] if POSED_MOVING_PHASE == "coil0" else None
    return tools.shot_sense(maps, masks, voxel, device=device, moving_phase=moving)


def sense_coil_batch(coils: int, grid: tuple[int, ...]) -> int:
    """Return the coils per slab of a SENSE encoding over ``grid``: ``0``, every coil at once, where they fit in ``SENSE_SLAB_BYTES``, else as many as fit, at least one."""
    fitting = SENSE_SLAB_BYTES // (SENSE_BYTES_PER_POINT * math.prod(grid))
    return 0 if fitting >= coils else max(1, int(fitting))


def smooth_phase(image):
    """Return the unit-magnitude phase of ``image`` low-passed in plane.

    Parameters
    ----------
    image : torch.Tensor
        Complex ``(z, y, x)`` image, the transform centred.

    Returns
    -------
    torch.Tensor
        ``exp(i angle(g * image))``, complex64, ``g`` a Gaussian k-space
        window of ``PHASE_SMOOTHING_LINES`` lines over ``y`` and ``x``.
    """
    import bartorch
    import torch

    image = image.to(torch.complex64)
    ny, nx = image.shape[-2:]
    y = torch.arange(ny, dtype=torch.float32, device=image.device) - ny // 2
    x = torch.arange(nx, dtype=torch.float32, device=image.device) - nx // 2
    window = torch.exp(
        -(y[:, None] ** 2 + x[None, :] ** 2) / (2 * PHASE_SMOOTHING_LINES**2)
    )
    axes = (-1, -2)
    kspace = bartorch.fft(image, axes, unitary=True).reshape(image.shape)
    smooth = bartorch.fft(kspace * window, axes, inverse=True, unitary=True)
    return torch.exp(1j * torch.angle(smooth.reshape(image.shape))).to(torch.complex64)


def partial_fourier_axes(sampled: np.ndarray) -> bool:
    """Return whether any axis of the boolean mask ``sampled`` is partial Fourier (:func:`bartorch.apps.partial_fourier_range`)."""
    from bartorch import apps

    return any(
        apps.partial_fourier_range(sampled, axis) is not None
        for axis in range(sampled.ndim)
    )


def wavelet_axes(shape: tuple[int, ...], axes: tuple[int, ...]) -> tuple[int, ...]:
    """Return the ``axes`` of an image of ``shape`` with at least ``WAVELET_MIN_POINTS`` points."""
    return tuple(axis for axis in axes if shape[axis] >= WAVELET_MIN_POINTS)


def averaged(buffer: ReconBuffer) -> np.ndarray:
    """Return the k-space of ``buffer``, ``(coils, *encoded, readout)``, its averages summed."""
    kspace = buffer.kspace
    if "average" in buffer.axes:
        kspace = kspace.sum(axis=buffer.axes.index("average"))
    return kspace


def _volume(
    buffer: ReconBuffer, shape: tuple[int, ...], out: np.ndarray | None = None
) -> np.ndarray:
    """Return the k-space of a wave-CAIPI buffer on the ``(partitions, lines)`` grid of ``shape``, zero where nothing was placed.

    Written into ``out``, ``(coils, z, y, readout)`` and zero outside the
    buffer's window, when given.
    """
    window = _window(buffer)
    if buffer.compact:
        lines, _, samples = buffer.readouts()
        if out is None:
            out = np.zeros(
                (samples.shape[0], *shape[:2], samples.shape[-1]), samples.dtype
            )
        z, y = lines[:, 0] + window[0].start, lines[:, 1] + window[1].start
        out[:, z, y] = samples
        return out
    kspace = buffer.kspace
    if out is None:
        out = np.zeros((kspace.shape[0], *shape[:2], kspace.shape[-1]), kspace.dtype)
    out[(slice(None), *window)] = kspace
    return out


def _sampled_readouts(buffer: ReconBuffer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a wave-CAIPI buffer's sampled lines ``(lines, 2)`` as ``(z, y)`` grid indices, their sampled readout points ``(lines, readout)`` and their k-space ``(coils, lines, readout)``."""
    window = _window(buffer)
    lines, mask, kspace = buffer.readouts()
    lines = lines + np.array([window[0].start, window[1].start], dtype=np.int64)
    return lines, mask, np.ascontiguousarray(kspace, dtype=np.complex64)


def _sampled(buffer: ReconBuffer, shape: tuple[int, ...]) -> np.ndarray:
    """Return the ``(z, y, readout)`` samples of a wave-CAIPI buffer placed on the grid of ``shape``."""
    mask = buffer.mask
    grid = np.zeros((*shape[:2], mask.shape[-1]), dtype=bool)
    grid[_window(buffer)] = mask
    return grid


def _window(buffer: ReconBuffer) -> tuple[slice, slice]:
    """Return the ``(partition, phase_encode)`` window of a wave-CAIPI buffer on its grid."""
    return tuple(
        slice(buffer.origin.get(name, 0), buffer.origin.get(name, 0) + extent)
        for name, extent in zip(
            ("partition", "phase_encode"), buffer.mask.shape[:2], strict=True
        )
    )


def _wave_trajectory(buffer: ReconBuffer, ref: ReconBuffer) -> np.ndarray:
    """Return the wave's k-space ``(readout, 2)`` along the partition and phase encodes, in 1/m.

    A wave-encoded readout's trajectory less that of the wave-free readout of
    the same line; the readouts' trajectories are ``(x, y, z)``.

    Raises
    ------
    ValueError
        If no line was acquired both with and without the wave.
    """
    origin = (ref.origin.get("partition", 0), ref.origin.get("phase_encode", 0))
    calibrated = ref.mask.any(axis=-1)
    for z, y in np.argwhere(buffer.mask.any(axis=-1)):
        rz, ry = z - origin[0], y - origin[1]
        inside = 0 <= rz < calibrated.shape[0] and 0 <= ry < calibrated.shape[1]
        if inside and calibrated[rz, ry]:
            moved = buffer.trajectory[:, z, y] - ref.trajectory[:, rz, ry]
            return np.stack([moved[2], moved[1]], axis=-1)
    raise ValueError(
        "no line was acquired both with and without the wave, so the wave's "
        "trajectory cannot be told from its line's"
    )
