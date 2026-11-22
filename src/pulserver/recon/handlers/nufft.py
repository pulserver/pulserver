"""Non-Cartesian parallel-imaging compressed-sensing reconstruction with bartorch, as ``bart nlinv -t`` and ``bart pics -t``."""

from __future__ import annotations

__all__ = ["PLUGIN", "NufftRecon"]

import numpy as np

from ...mrd._acquisitions import AcquisitionFlag
from ...mrd._images import center_crop
from .._buffers import ReconBuffer, ReconData
from .._correct import Corrections
from ..gadgets import CompressChannels, Prewhiten
from ..plugin import ReconContext, ReconPlugin, ReconResult
from .pics import VIRTUAL_COILS, averaged, nlinv_estimate, wavelet_axes

#: Readouts that open a stream with no calibration readout and give its
#: virtual channels: each crosses the k-space centre.
LEADING_READOUTS = 64


class NufftRecon(ReconPlugin):
    """Image of each slice, contrast, cardiac phase, set and repetition of a non-Cartesian scan, a ``pics`` solve made as each closes.

    Each readout is whitened with the noise measurement of the stream
    (:class:`~pulserver.recon.Prewhiten`) and projected, as it arrives, onto
    ``virtual_coils`` channels (:class:`~pulserver.recon.CompressChannels`),
    by one basis for the stream from its calibration readouts or, where it
    has none, from its first ``LEADING_READOUTS`` readouts, so no later step
    holds every receive channel; noise readouts are consumed by the
    whitening and phase-correction readouts are rejected. The coil
    sensitivities are fitted by nonlinear inversion to the samples of the unit
    near the k-space centre, on a grid of those samples
    (:func:`~pulserver.recon.handlers.pics.nlinv_estimate`,
    ``bart nlinv -m 1 --phase-pole 0 -t``), whatever calibration the stream
    or the exam holds: :func:`~pulserver.recon.coil_maps` estimates from
    Cartesian calibration k-space only.

    The image minimises ``|D (F S x - y)|^2 + lambda |W x|_1`` over ``x``
    (``bart pics -t -p D -R W``), ``F`` being bartorch's NUFFT, ``S`` the coil
    sensitivities, ``W`` the wavelet transform over the spatial axes the
    trajectory encodes of at least ``WAVELET_MIN_POINTS`` points, and ``D`` the
    square root of the trajectory's Pipe-Menon density compensation
    (:func:`bartorch.estimate_density`), which preconditions the solve (Baron
    et al., Magn Reson Med 2018). The step is the reciprocal of the largest
    eigenvalue of the normal operator (``bart pics -e``). An image is its
    averages summed, and its values are those of the solve but for the
    corrections below.

    The samples, the maps, the density and the vectors of the solve stay on
    the host, where the maps and the density are estimated. The encoding is
    built on ``context.device``, the trajectory with it, and brings the rest
    over a coil at a time as it applies.

    The trajectory is the one the proxy's enrichment writes, which
    :meth:`~pulserver.recon.ReconBuffer.grid_trajectory` scales to the image
    grid. The readouts of a unit are its shots, whichever segment (a PROPELLER
    blade) and line they carry, and one solve takes them all. A shot at which
    no readout was placed is not a sample, nor is a sample past the image
    matrix, ``|k| > N / 2`` along an axis of ``N`` points, as the corners of a
    PROPELLER blade are: the solve is on the matrix's own grid. A stack of
    blades, spokes or spirals is Fourier transformed along its partitions first
    and fitted partition by partition. A trajectory that encodes kz, with no
    partitions, is one three-dimensional solve, its maps fitted over three
    spatial axes.

    A unit closes as that of
    :class:`~pulserver.recon.handlers.pics.PicsRecon` does, and also once the
    last readout of each of its segments has arrived. bartorch is imported when
    the first image is made.

    The image is corrected as that of
    :class:`~pulserver.recon.handlers.pics.PicsRecon` is
    (:class:`~pulserver.recon.Corrections`): the complex image of each solve
    is Fermi filtered over its axes before its magnitude is taken, and a
    stack's k-space along its partitions before they are transformed, by the
    profile of the window over the stack's extent.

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
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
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
        compression = (
            ()
            if virtual_coils is None
            else (CompressChannels(virtual_coils, leading=LEADING_READOUTS),)
        )
        super().__init__(
            gadgets=[Prewhiten(), *compression],
            triggers={
                "imaging": AcquisitionFlag.LAST_IN_SLICE
                | AcquisitionFlag.LAST_IN_SEGMENT
            },
            axes=("average", "segment"),
            reject_flags=AcquisitionFlag.IS_PHASECORR_DATA,
        )
        self.wavelet = wavelet
        self.iterations = iterations
        self.virtual_coils = virtual_coils
        self.kspace_filter = kspace_filter
        self.gradient_unwarp = gradient_unwarp
        self.intensity_correction = intensity_correction

    def startup(self, context: ReconContext) -> None:
        super().startup(context)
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
        if data.data is None:
            return None
        buffer = data.data
        grid = buffer.grid_trajectory()
        if grid is None:
            raise ValueError(
                "a non-Cartesian reconstruction needs the readouts' trajectory"
            )
        kspace, trajectory, played = _by_shots(buffer, grid)
        image = self._fitted(
            kspace, trajectory, played, buffer.image_shape, context.device
        )
        history = ["PULSERVER", "PYTHON", "PICS"]
        corrections = self.corrections
        if corrections is not None:
            image = corrections.unwarped(image, context, data)
            history += corrections.applied()
        result = ReconResult(image, attributes={"ImageProcessingHistory": history})
        if corrections is not None:
            result = corrections.intensity_corrected(result, data)
        return result

    def _fitted(
        self,
        kspace: np.ndarray,
        trajectory: np.ndarray,
        played: np.ndarray,
        shape: tuple[int, ...],
        device: str | None,
    ) -> np.ndarray:
        """Return the magnitude image of ``(coils, [partitions,] shots, samples)`` k-space.

        ``trajectory`` is ``([partitions,] shots, samples, 3)`` and ``played``
        ``([partitions,] shots)``; only the shots flagged in ``played`` are
        samples. The image is the last two axes of ``shape``, one per
        partition, or its last three where the trajectory encodes kz and there
        are no partitions: one volume.

        Raises
        ------
        ValueError
            If the trajectory encodes kz and ``shape`` has two axes.
        """
        volume = None
        if played.ndim == 1 and trajectory[..., 2].any():
            if len(shape) < 3:
                raise ValueError(
                    "a trajectory that encodes kz needs a three-dimensional image matrix"
                )
            volume = tuple(int(n) for n in shape[-3:])
        extent = shape[-2:] if volume is None else volume
        if played.ndim == 2:
            if self.corrections is not None:
                kspace = self.corrections.filtered_along(
                    kspace, 1, (played.shape[0], *extent)
                )
            import bartorch
            import torch

            planes = torch.from_numpy(np.ascontiguousarray(kspace))
            kspace = bartorch.fft(planes, 1, inverse=True, unitary=True).reshape(
                planes.shape
            ).numpy() / float(np.sqrt(planes.shape[1]))
            stack = [
                (kspace[:, part], trajectory[part], played[part])
                for part in range(played.shape[0])
            ]
        else:
            stack = [(kspace, trajectory, played)]
        images = []
        for samples, points, shots in stack:
            if not shots.any():
                images.append(np.zeros(extent, dtype=np.float32))
                continue
            if not shots.all():
                samples, points = samples[:, shots], points[shots]
            image = self._solved(samples, points, device, extent)
            if image.shape != tuple(extent):
                raise ValueError(
                    f"the solve's grid {image.shape} is not the image matrix {extent}"
                )
            images.append(np.array(center_crop(image, extent)))
        return np.stack(images) if len(images) > 1 else images[0]

    def _solved(
        self,
        samples: np.ndarray,
        points: np.ndarray,
        device: str | None,
        shape: tuple[int, ...],
    ) -> np.ndarray:
        """Return the magnitude image of ``(coils, shots, samples)`` k-space and its ``(shots, samples, 3)`` trajectory.

        The image is the ``(y, x)`` plane or the ``(z, y, x)`` volume ``shape``,
        from the samples the matrix holds (:func:`_within`), Fermi filtered as a
        complex image where the stream's :attr:`corrections` say so.
        """
        import bartorch
        import torch
        from bartorch import apps, priors

        samples, points = _within(samples, points, shape)
        volume = tuple(shape) if len(shape) == 3 else None
        samples = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.complex64))
        points = torch.from_numpy(np.ascontiguousarray(points))
        axes = 2 if volume is None else 3
        maps = nlinv_estimate(samples, points, volume)
        grid = tuple(maps.shape[-axes:])
        encoded = wavelet_axes(grid, tuple(range(-1, -axes - 1, -1)))
        density = bartorch.estimate_density(
            points[..., :axes].reshape(-1, axes), grid
        ).reshape(points.shape[:-1])
        image = apps.pics(
            samples,
            maps,
            traj=points if device is None else points.to(device),
            pattern=density.sqrt(),
            regularizers=priors.Wavelet(encoded, self.wavelet),
            maxiter=self.iterations,
            eigen_step=True,
        )
        image = image.cpu().numpy().reshape(maps.shape[-axes:])
        if self.corrections is not None:
            image = self.corrections.filtered(image)
        return np.abs(image)


def _within(
    samples: np.ndarray, points: np.ndarray, extent: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the samples of ``(coils, shots, samples)`` k-space inside the ellipse the image matrix holds, with their ``(shots, samples, 3)`` points; as one shot where any lies outside.

    Along an axis of ``N`` points the matrix holds ``|k| <= N / 2``. A sample
    beyond it, as the corners of a PROPELLER blade are, would grow the grid
    bartorch sizes to the farthest sample, and the image cropped from that
    grid to the matrix would be magnified by the ratio of the two.
    """
    axes = len(extent)
    half = 0.5 * np.asarray(extent[::-1], dtype=np.float64)
    inside = np.square(points[..., :axes] / half).sum(axis=-1) <= 1.0 + 1e-6
    if inside.all():
        return samples, points
    return samples[:, inside][:, None], points[inside][None]


def _by_shots(
    buffer: ReconBuffer, grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the readouts of a unit with its segments and phase encodes folded into one shots axis.

    The k-space is ``(coils, [partitions,] shots, samples)``, its averages
    summed and its samples those the readouts placed; the trajectory,
    ``([partitions,] shots, samples, 3)``, is that of the first average; and
    the boolean ``([partitions,] shots)`` is true for each shot a readout was
    placed at. Shots run segment by segment, in the order of the buffer's axes.
    A partition axis along which readouts were placed at one position only is
    not a stack and is dropped: the header lays one out along the ``Matrix`` z
    of a trajectory that encodes kz itself and writes no ``PAR``.
    """
    axes = list(buffer.axes[1:-1])
    kspace, mask = averaged(buffer), buffer.mask
    if "average" in axes:
        average = axes.index("average")
        grid, mask = grid.take(0, axis=average), mask.any(axis=average)
        axes.pop(average)
    first, last = buffer.readout
    span = slice(first, last + 1)
    kspace, grid, mask = kspace[..., span], grid[..., span, :], mask[..., span]
    played = mask.any(axis=-1)
    lead: tuple[int, ...] = ()
    if "partition" in axes:
        partition = axes.index("partition")
        rest = tuple(axis for axis in range(played.ndim) if axis != partition)
        (planes,) = np.nonzero(played.any(axis=rest))
        if planes.size == 1:
            kspace = kspace.take(planes[0], axis=1 + partition)
            grid = grid.take(planes[0], axis=partition)
            played = played.take(planes[0], axis=partition)
        else:
            kspace = np.moveaxis(kspace, 1 + partition, 1)
            grid = np.moveaxis(grid, partition, 0)
            played = np.moveaxis(played, partition, 0)
            lead = (played.shape[0],)
    coils, samples = kspace.shape[0], kspace.shape[-1]
    return (
        kspace.reshape(coils, *lead, -1, samples),
        grid.reshape(*lead, -1, samples, 3),
        played.reshape(*lead, -1),
    )


PLUGIN = NufftRecon()
