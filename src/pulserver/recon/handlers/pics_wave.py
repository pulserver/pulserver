"""Wave-CAIPI parallel-imaging compressed-sensing reconstruction with bartorch: the readouts' wave fitted to their wave-free calibration and solved through its point-spread function, as ``bart pics`` with a wave operator."""

from __future__ import annotations

__all__ = ["PLUGIN", "PicsWaveRecon", "WaveCaipi", "wave_echoes"]

from typing import Any

import numpy as np

from ...mrd._images import center_crop
from .._buffers import ReconBuffer, ReconData
from ..plugin import ReconContext
from .pics import (
    PicsRecon,
    compressed,
    joint_weight,
    nlinv_estimate,
    wavelet_axes,
)


class WaveCaipi:
    """The wave-CAIPI path of a :class:`~pulserver.recon.handlers.pics.PicsRecon`: a unit of a non-Cartesian encoding space is a wave-CAIPI volume, reconstructed by :meth:`wave_image`.

    Mixed in ahead of :class:`~pulserver.recon.handlers.pics.PicsRecon` or a
    subclass of it, whose :meth:`unit_image` keeps the units of Cartesian
    spaces, such as the wave-free scans and calibrations of a wave scan.
    The readout oversampling the wave spreads the image into is kept.
    """

    def unit_image(
        self, context: ReconContext, data: ReconData
    ) -> tuple[ReconBuffer, ReconData, np.ndarray] | None:
        """Return the unit's buffer, its data and its image, as :meth:`PicsRecon.unit_image <pulserver.recon.handlers.pics.PicsRecon.unit_image>`: by :meth:`wave_image` where its encoding space is not Cartesian."""
        buffer = data.data
        if buffer is None or buffer.space.cartesian:
            return super().unit_image(context, data)
        data = compressed(context, data, self.virtual_coils)
        return data.data, data, self.wave_image(context, data)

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
                f"pics_wave reconstructs a non-Cartesian encoding space as one wave-CAIPI "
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


class PicsWaveRecon(WaveCaipi, PicsRecon):
    """Images of :class:`~pulserver.recon.handlers.pics.PicsRecon`, a wave-CAIPI volume's by :meth:`~WaveCaipi.wave_image`.

    Parameters
    ----------
    wavelet : float, default=0.005
        ``lambda``, relative to the data scaling ``pics`` estimates.
    iterations : int, default=30
        Iterations of the solve.
    virtual_coils, kspace_filter, gradient_unwarp, intensity_correction
        As :class:`~pulserver.recon.handlers.pics.PicsRecon`.
    """


PLUGIN = PicsWaveRecon()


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
    those readouts alone, ``(echoes, coils, lines, readout)``. Positions
    ``(echoes, lines, 2)`` give each echo its own readouts, trailing ``-1``
    padding an echo that has fewer, its samples there zero: the echoes are
    then the frames of one :class:`bartorch.linop.WaveSense` with an
    identity basis.
    ``waves`` is divided by the scaling in place.
    FISTA runs over ``prior``: ``"wavelet"`` keeps or zeroes a coefficient in
    every echo together (:class:`bartorch.priors.Wavelet` with ``joint_axes``
    the echo axis), of weight :func:`~pulserver.recon.handlers.pics.joint_weight` of ``weight``; ``"llr"`` penalises the nuclear norm of each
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
    per_echo = positions is not None and torch.as_tensor(positions).ndim == 3
    if per_echo:
        positions = torch.as_tensor(positions, dtype=torch.int64)
        sampling = {"positions": positions[0][(positions[0] >= 0).all(-1)]}
    elif positions is not None:
        sampling = {"positions": torch.as_tensor(positions, dtype=torch.int64)}
    else:
        if pattern is None:
            pattern = waves[0].abs().sum(dim=0) > 0
        sampling = {"pattern": torch.as_tensor(pattern).to(torch.complex64)}
    readout = int(waves.shape[-1])
    first = linop.WaveSense(
        maps, shape, readout, centred=True, psf=psf, device=device, **sampling
    )
    first_samples = (
        waves[0][:, : int(sampling["positions"].shape[0])] if per_echo else waves[0]
    )
    scaling = optim.data_scaling(first_samples, A=first) or 1.0
    del first, first_samples
    if per_echo:
        sampling = {
            "positions": positions,
            "basis": torch.eye(echoes, dtype=torch.complex64),
        }
    encoding = linop.WaveSense(
        maps,
        (echoes, *shape),
        readout,
        centred=True,
        psf=psf,
        device=device,
        **sampling,
    )
    data = waves.mul_(1.0 / scaling)
    if per_echo:
        # The frames of a basis encoding follow the coils.
        data = data.transpose(0, 1).contiguous()
    solve = optim.FISTA(term, maxiter=iterations)
    image = solve(data, encoding)
    return image.mul_(scaling).to("cpu")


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
