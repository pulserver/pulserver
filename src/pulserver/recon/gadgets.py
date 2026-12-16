"""Gadgets applied to each readout on arrival: prewhitening, coil compression, asymmetric-echo filling and readout oversampling removal."""

from __future__ import annotations

__all__ = [
    "CompressChannels",
    "Prewhiten",
    "RemoveReadoutOversampling",
    "ZeroFillAsymmetricEcho",
]

import logging
from typing import Any

import numpy as np

from ..mrd._acquisitions import AcquisitionFlag
from ..mrd._metadata import acquisition_label, has_acquisition_flag
from ._buffers import discards, echo_centre
from ._calibration import (
    MissingCalibration,
    Whitening,
    basis_of,
    coil_labels,
    digest,
    geometric_basis_of,
    geometric_basis_on,
    projected_readout,
    projected_readouts,
)
from ._units import carries
from .plugin import NOISE_COVARIANCE, Gadget

#: The flags either of which marks a navigator readout: pypulseqpp's ``NAV``
#: label, or ``RTFEEDBACK``.
NAVIGATOR = AcquisitionFlag.IS_NAVIGATION_DATA | AcquisitionFlag.IS_RTFEEDBACK_DATA

#: Readouts that are not sampled on the imaging grid: the gadgets pass them on
#: as they are.
_OFF_GRID = NAVIGATOR | AcquisitionFlag.IS_NOISE_MEASUREMENT

#: Readouts that take the channels of the scan they are played in: navigators
#: and odd/even phase references.
_FOLLOWING = NAVIGATOR | AcquisitionFlag.IS_PHASECORR_DATA

#: The flags either of which marks a calibration readout: pypulseqpp's ``REF``
#: and ``IMA`` labels.
CALIBRATION = (
    AcquisitionFlag.IS_PARALLEL_CALIBRATION
    | AcquisitionFlag.IS_PARALLEL_CALIBRATION_AND_IMAGING
)

#: The flags that end the readouts of an image or a segment, any of which a
#: unit may close at: a :class:`CompressChannels` that batches its readouts
#: gives on those it holds at each.
_ENDS_IMAGE = (
    AcquisitionFlag.LAST_IN_SLICE
    | AcquisitionFlag.LAST_IN_CONTRAST
    | AcquisitionFlag.LAST_IN_PHASE
    | AcquisitionFlag.LAST_IN_REPETITION
    | AcquisitionFlag.LAST_IN_SET
    | AcquisitionFlag.LAST_IN_AVERAGE
    | AcquisitionFlag.LAST_IN_SEGMENT
    | AcquisitionFlag.LAST_IN_MEASUREMENT
)


class Prewhiten(Gadget):
    """Whiten the channels of each readout with the stream's noise measurement.

    Readouts flagged ``IS_NOISE_MEASUREMENT`` are collected and consumed: no
    unit receives them. At the first readout that is not noise, the whitening
    matrix ``W`` is computed from the collected samples, with ``W Ψ W^H = I``
    for their channel covariance ``Ψ`` (:func:`bartorch.tools.whiten`), and is
    stored in ``context.noise``. Every readout of the stream, that one
    included, is then multiplied by ``W`` from the left, so the noise of the
    whitened channels has unit covariance. A readout whose ``sample_time_us``
    differs from that of the noise readouts is also multiplied by the square
    root of the ratio of the two, the noise variance of a sample being
    inversely proportional to its dwell time. Noise readouts after that first
    readout are consumed and not used.

    Without noise readouts, ``W`` is the exam's ``NOISE_COVARIANCE``, which
    :meth:`startup` loads when its coil labels are those of the header. With
    neither, readouts pass unchanged and a warning is logged once. A plugin
    that rejects noise readouts with ``reject_flags`` gives the gadget no noise
    to estimate from. Noise readouts of zeros, which a noiseless simulation
    plays, count as none. bartorch is imported when ``W`` is computed.

    Corresponds to Gadgetron's ``NoiseAdjustGadget``.

    Parameters
    ----------
    required : bool, default=False
        Raise :class:`~pulserver.recon.MissingCalibration`, rather than log a
        warning, at the first readout that is not noise when there is no ``W``
        to apply.

    Raises
    ------
    ValueError
        From a call, if the collected noise has at most as many samples as
        channels, or a readout does not have the channels of ``W``.

    Examples
    --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.Prewhiten()
        >>> gadget.startup(context)
        >>> for _ in range(2):
        ...     noise = readout(rng.standard_normal((2, 16)))
        ...     noise.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
        ...     _ = gadget(noise, noise.data)
        >>> acquisition = readout(np.ones((2, 8)))
        >>> gadget(acquisition, acquisition.data).shape
        (2, 8)
        >>> context.noise.matrix.shape
        (2, 2)
    """

    def __init__(self, required: bool = False) -> None:
        self.required = required

    def startup(self, context):
        """Begin a stream; take the exam's stored noise covariance when its coil labels are those of the header.

        Parameters
        ----------
        context : ReconContext
            The stream's scan context; ``context.noise`` is reset.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.Prewhiten()
        >>> gadget.startup(context)
        >>> context.noise is None
        True
        """
        super().startup(context)
        self._noise: list[np.ndarray] = []
        self._dwell_us: float | None = None
        self._resolved = False
        context.noise = None
        stored = context.exam.get(NOISE_COVARIANCE)
        if isinstance(stored, Whitening) and stored.coils == coil_labels(
            context.header
        ):
            context.noise = stored

    def __call__(self, acquisition: Any, data: np.ndarray) -> np.ndarray | None:
        if has_acquisition_flag(acquisition, "ACQ_IS_NOISE_MEASUREMENT"):
            # A noiseless simulation's noise readouts hold only zeros: they
            # state no covariance and count as no noise readouts.
            if not self._resolved and np.any(data):
                self._noise.append(np.array(data))
                self._dwell_us = self._dwell_us or _dwell(acquisition)
            return None
        if not self._resolved:
            self._resolve()
        whitening = self.context.noise
        return data if whitening is None else _whitened(whitening, acquisition, data)

    def publish(self) -> None:
        """Store the whitening of the stream as the exam's ``NOISE_COVARIANCE``.

        For the ``finish`` of a plugin that reconstructs a noise series, whose
        readouts are all noise, so that no readout resolves the whitening.

        Raises
        ------
        MissingCalibration
            If the stream has neither noise readouts nor a stored covariance.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.Prewhiten()
        >>> gadget.startup(context)
        >>> for _ in range(2):
        ...     noise = readout(rng.standard_normal((2, 16)))
        ...     noise.setFlag(ismrmrd.ACQ_IS_NOISE_MEASUREMENT)
        ...     _ = gadget(noise, noise.data)
        >>> gadget.publish()
        >>> list(context.exam)
        ['noise_covariance']
        """
        if self._noise:
            self._resolve()
        if self.context.noise is None:
            raise MissingCalibration("the stream has no noise to publish")
        self.context.exam[NOISE_COVARIANCE] = self.context.noise

    def _resolve(self) -> None:
        context = self.context
        if self._noise:
            context.noise = _whitening(self._noise, self._dwell_us, context.header)
            self._noise = []
        elif context.noise is None:
            message = (
                "readouts are not prewhitened: the stream has no noise readouts "
                "before its first other readout, and the exam stores no noise "
                "covariance for its coil labels"
            )
            if self.required:
                raise MissingCalibration(message)
            logging.getLogger(__name__).warning(message)
        self._resolved = True


class CompressChannels(Gadget):
    """Project the receive channels of each readout onto ``n_virtual`` virtual channels as it arrives.

    The calibration readouts (``REF`` or ``IMA``) that lead a scan are held
    until the first readout that is not one, and, where the header's encoding
    limits state several slices, until every slice has given calibration
    readouts, as a stack of single-shot trains each carrying its own does: a
    basis from one slice of a stack leaves out the sensitivities of a
    close-fitting array at the others. The basis is the eigenvectors of
    the channel covariance of every sample of the held readouts of the first
    contrast, of all of them where none is of the first contrast
    (:func:`bartorch.tools.cc`), of which the ``n_virtual`` with the largest
    eigenvalues are kept. It is stored in ``context.coil_compression``, so the
    maps :func:`~pulserver.recon.coil_maps` estimates record it. The held
    readouts are then given on, projected, ahead of that readout, and every
    later readout is projected as it arrives, so a buffer holds
    ``n_virtual`` channels. Readouts held when the stream ends are given on
    by :meth:`release`.

    Navigator and odd/even phase-reference readouts are held, projected and
    given on with the readouts around them, so every readout of a buffer or a
    phase fit has the same channels; they give no basis. A Cartesian stream
    whose first readout of neither kind is not a calibration readout holds
    its readouts until every slice its header's encoding limits state has
    read the k-space centre line of their encoding space, the header's
    ``center``, and they give the basis. A stream of an encoding
    space the header does not state as Cartesian that opens without
    calibration holds its first ``leading`` readouts of neither kind, as a
    non-Cartesian scan whose every readout crosses the k-space centre does,
    and they give the basis; with ``leading`` 0 it passes unchanged. A stream
    whose readouts have no more than ``n_virtual`` channels passes unchanged,
    as do noise readouts. Place the gadget after
    :class:`Prewhiten`, so the basis is that of whitened channels, and before
    any gadget that changes the header of a readout: a held readout is given
    on with its acquisition as this gadget received it.

    With ``geometric``, the basis is one per position along the readout in
    image space, estimated from the held calibration readouts on their
    readout grid, neighbouring bases rotated onto each other so each virtual
    channel's sensitivity stays smooth along the readout (Zhang et al., Magn
    Reson Med 2013, doi:10.1002/mrm.24267), and each readout is projected
    position by position. A
    readout is taken onto its grid by ``grid(acquisition, samples)``, which
    returns ``(matrix, reverse[, on_grid])`` with ``data @ matrix`` the
    readout on the grid, run backwards where ``reverse``, or ``None`` for a
    readout sampled on its grid; the projected readout is returned on its own
    samples, so the resampling that follows takes it onto the grid unchanged,
    or with ``on_grid`` on the grid itself, marked so that the resampling
    passes it on. Without
    ``grid`` every readout is taken as sampled on its grid. A readout whose
    grid is of another length than the basis's, as that of a field pair
    sampled on its own matrix, is projected by the basis resampled onto its
    grid by physical position (``geometric_basis_on``), the two grids'
    ``(columns, fov)`` given by ``geometry(space)`` for their encoding
    spaces; without ``geometry`` it cannot be projected.

    With ``batch`` above 1, readouts after the basis are held and given on
    projected together, in the order they arrived, by one product on the
    reconstruction's device (``context.device``, the host where ``None``;
    ``projected_readouts``): once ``batch`` are held, and at a readout
    that ends an image or a segment (``LAST_IN_SLICE``, ``CONTRAST``,
    ``PHASE``, ``REPETITION``, ``SET``, ``AVERAGE``, ``SEGMENT`` or
    ``MEASUREMENT``), so a unit closing at any of them waits for none. A
    navigator or phase-reference readout, and the readout after a run of
    them, is given on at once with those held before it: the fits later
    gadgets make of it, such as a read-gradient delay, can change the grid
    the next readouts are projected through. The readouts are those
    ``batch`` 1 gives, to single-precision round-off.

    Corresponds to Gadgetron's ``PCACoilGadget`` and
    ``CoilReductionGadget``.

    Parameters
    ----------
    n_virtual : int
        Virtual channels kept.
    geometric : bool, default=False
        Keep a basis per position along the readout.
    leading : int, default=0
        Readouts that give the basis of a stream of a non-Cartesian encoding
        space that opens with no calibration readout.
    batch : int, default=1
        Most readouts projected together; 1 projects each as it arrives.

    Raises
    ------
    ValueError
        If ``n_virtual`` or ``batch`` is below 1, or ``leading`` is negative.

    Attributes
    ----------
    grid : Callable or None
        Takes ``(acquisition, samples)`` to the readout's grid matrix and
        direction.
    geometry : Callable or None
        Takes an encoding space to the ``(columns, fov)`` of its readout grid,
        ``fov`` in m, or ``None``.

    Examples
    --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.CompressChannels(1)
        >>> gadget.startup(context)
        >>> for line in range(3):
        ...     acquisition = readout(rng.standard_normal((2, 8)))
        ...     acquisition.idx.kspace_encode_step_1 = line
        ...     given = gadget(acquisition, acquisition.data)
        >>> [readout.shape for _, readout in given]
        [(1, 8), (1, 8), (1, 8)]
        >>> context.coil_compression.n_virtual
        1
    """

    grid = None
    geometry = None

    def __init__(
        self, n_virtual: int, geometric: bool = False, leading: int = 0, batch: int = 1
    ) -> None:
        if n_virtual < 1:
            raise ValueError(f"n_virtual is {n_virtual}; it has to be at least 1")
        if leading < 0:
            raise ValueError(f"leading is {leading}; it cannot be negative")
        if batch < 1:
            raise ValueError(f"batch is {batch}; it has to be at least 1")
        self.n_virtual = int(n_virtual)
        self.geometric = bool(geometric)
        self.leading = int(leading)
        self.batch = int(batch)

    def _placement(self, acquisition: Any, data: np.ndarray, basis: Any) -> tuple:
        """Return the basis and the grid a readout is projected by (:func:`projected_readout`)."""
        if basis.matrix.ndim == 2:
            return basis, None
        grid = None if self.grid is None else self.grid(acquisition, data.shape[-1])
        columns = data.shape[-1] if grid is None else grid[0].shape[-1]
        if columns != basis.matrix.shape[0]:
            basis = self._resampled(acquisition, basis, columns)
        return basis, grid

    def _project(self, acquisition: Any, data: np.ndarray, basis: Any) -> np.ndarray:
        return projected_readout(data, *self._placement(acquisition, data, basis))

    def _projected(self, held: list, basis: Any) -> list[tuple[Any, np.ndarray]]:
        """Return ``(acquisition, readout)`` pairs projected together, one call per basis."""
        placed = [self._placement(a, d, basis) for a, d in held]
        device = getattr(self.context, "device", None)
        projected: list[Any] = [None] * len(held)
        for chosen in {id(on): on for on, _ in placed}.values():
            rows = [i for i, (on, _) in enumerate(placed) if on is chosen]
            readouts = projected_readouts(
                [held[i][1] for i in rows], chosen, [placed[i][1] for i in rows], device
            )
            for row, readout in zip(rows, readouts, strict=True):
                projected[row] = readout
        return [
            (acquisition, readout)
            for (acquisition, _), readout in zip(held, projected, strict=True)
        ]

    def _resampled(self, acquisition: Any, basis: Any, columns: int) -> Any:
        """Return the geometric ``basis`` on the readout grid of the space of ``acquisition``, by :attr:`geometry`; ``basis`` where it cannot be placed."""
        space = int(acquisition_label(acquisition, "encoding_space_ref", 0) or 0)
        key = (basis.id, space, columns)
        if key not in self._on_spaces:
            source = None if self.geometry is None else self.geometry(self._space)
            target = None if self.geometry is None else self.geometry(space)
            if source is None or target is None or target[0] != columns:
                return basis
            self._on_spaces[key] = geometric_basis_on(
                basis, source[1], columns, target[1]
            )
        return self._on_spaces[key]

    def startup(self, context):
        """Begin a stream with no readout held.

        Parameters
        ----------
        context : ReconContext
            The stream's scan context; its header gives the k-space centre
            line and slice count of each encoding space.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.CompressChannels(1)
        >>> gadget.startup(context)
        >>> gadget.release()
        []
        """
        super().startup(context)
        self._held: list[tuple[Any, np.ndarray]] = []
        self._held_calibrated: dict[int, set[int]] = {}
        self._held_leading = 0
        self._queued: list[tuple[Any, np.ndarray]] = []
        self._after_following = False
        self._passing = False
        self._centres = _kspace_centres(getattr(context, "header", None))
        self._slices = _slice_counts(getattr(context, "header", None))
        self._centred: set[int] = set()
        self._space = 0
        self._on_spaces: dict[tuple, Any] = {}

    def __call__(self, acquisition: Any, data: np.ndarray) -> Any:
        if self._passing or carries(acquisition, AcquisitionFlag.IS_NOISE_MEASUREMENT):
            return [*self.release(), (acquisition, data)] if self._queued else data
        basis = self.context.coil_compression
        if basis is not None:
            if self.batch == 1:
                return self._project(acquisition, data, basis)
            return self._batched(acquisition, data)
        if data.shape[0] <= self.n_virtual:
            self._passing = True
            return self._unchanged(acquisition, data)
        self._held.append((acquisition, np.array(data)))
        if carries(acquisition, CALIBRATION):
            calibration_space = int(
                acquisition_label(acquisition, "encoding_space_ref", 0) or 0
            )
            self._held_calibrated.setdefault(calibration_space, set()).add(
                int(acquisition_label(acquisition, "slice", 0) or 0)
            )
        if not carries(acquisition, _FOLLOWING):
            self._held_leading += 1
        if carries(acquisition, CALIBRATION | _FOLLOWING):
            return None
        space = int(acquisition_label(acquisition, "encoding_space_ref", 0) or 0)
        calibrated = self._held_calibrated
        if any(
            len(slices) < self._slices.get(on, 1) for on, slices in calibrated.items()
        ):
            # Calibration read slice by slice, as a single-shot train carries
            # it: the basis waits for every slice its own space states.
            return None
        if not calibrated:
            # A Cartesian scan that opens with no calibration gives the basis
            # from its own readouts, up to the k-space centre of every slice;
            # any other from its first ``leading`` readouts.
            centre = self._at_centre(acquisition)
            if centre:
                self._centred.add(int(acquisition_label(acquisition, "slice", 0) or 0))
                centre = len(self._centred) >= self._slices.get(space, 1)
            if centre is None:
                if not self.leading:
                    self._passing = True
                    return self._unchanged(*self._held.pop())
                centre = self._held_leading >= self.leading
            if not centre:
                return None
        return self.release()

    def _at_centre(self, acquisition: Any) -> bool | None:
        """Return whether ``acquisition`` reads the k-space centre line of its encoding space; ``None`` where the header states no Cartesian space for it."""
        space = int(acquisition_label(acquisition, "encoding_space_ref", 0) or 0)
        if space not in self._centres:
            return None
        line, partition = self._centres[space]
        if int(acquisition_label(acquisition, "kspace_encode_step_1", 0) or 0) != line:
            return False
        return (
            partition is None
            or int(acquisition_label(acquisition, "kspace_encode_step_2", 0) or 0)
            == partition
        )

    def _unchanged(self, acquisition: Any, data: np.ndarray) -> Any:
        """Return ``data``, after the readouts held as they arrived when there are any."""
        held, self._held = self._held, []
        self._held_calibrated, self._held_leading = {}, 0
        return [*held, (acquisition, data)] if held else data

    def _batched(self, acquisition: Any, data: np.ndarray) -> Any:
        """Hold a readout to be projected with others, returning those held once they are given on."""
        following = carries(acquisition, _FOLLOWING)
        self._queued.append((acquisition, np.array(data)))
        ends = (
            following
            or self._after_following
            or len(self._queued) >= self.batch
            or carries(acquisition, _ENDS_IMAGE)
        )
        self._after_following = following
        return self.release() if ends else None

    def release(self) -> list[tuple[Any, np.ndarray]]:
        """Return the readouts held, projected onto the basis they give, in the order they arrived.

        Returns
        -------
        list of tuple
            ``(acquisition, readout)`` with ``n_virtual`` channels; empty when
            none is held.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.CompressChannels(1)
        >>> gadget.startup(context)
        >>> for line in range(2):
        ...     acquisition = readout(rng.standard_normal((2, 8)))
        ...     acquisition.idx.kspace_encode_step_1 = line
        ...     held = gadget(acquisition, acquisition.data)
        >>> held is None
        True
        >>> [readout.shape for _, readout in gadget.release()]
        [(1, 8), (1, 8)]
        """
        if not self._held and not self._queued:
            return []
        basis = self.context.coil_compression or self._basis()
        held, self._held, self._queued = [*self._held, *self._queued], [], []
        self._held_calibrated, self._held_leading = {}, 0
        if self.batch > 1:
            return self._projected(held, basis)
        return [
            (acquisition, self._project(acquisition, data, basis))
            for acquisition, data in held
        ]

    def _basis(self) -> Any:
        """Return the stream's basis, estimated from the held readouts when it has none."""
        if self.context.coil_compression is None:
            calibration = [
                (acquisition, data)
                for acquisition, data in self._held
                if carries(acquisition, CALIBRATION)
            ] or [
                (acquisition, data)
                for acquisition, data in self._held
                if not carries(acquisition, _FOLLOWING)
            ]
            first = [
                data
                for acquisition, data in calibration
                if int(acquisition_label(acquisition, "contrast", 0) or 0) == 0
            ]
            if self.geometric:
                lines = [
                    (acquisition, data)
                    for acquisition, data in calibration
                    if not carries(acquisition, _FOLLOWING)
                ] or calibration
                chosen = [
                    (acquisition, data)
                    for acquisition, data in lines
                    if int(acquisition_label(acquisition, "contrast", 0) or 0) == 0
                ] or lines
                self._space = int(
                    acquisition_label(chosen[0][0], "encoding_space_ref", 0) or 0
                )
                self.context.coil_compression = geometric_basis_of(
                    np.stack([self._on_grid(a, d) for a, d in chosen], axis=1),
                    self.n_virtual,
                )
                return self.context.coil_compression
            readouts = first or [data for _, data in calibration]
            self.context.coil_compression = basis_of(
                np.concatenate(readouts, axis=1), self.n_virtual
            )
        return self.context.coil_compression

    def _on_grid(self, acquisition: Any, data: np.ndarray) -> np.ndarray:
        """Return a readout on its grid, in image order."""
        grid = None if self.grid is None else self.grid(acquisition, data.shape[-1])
        if grid is None:
            return data
        matrix, reverse = grid
        line = data @ matrix
        return line[:, ::-1] if reverse else line


class ZeroFillAsymmetricEcho(Gadget):
    """Zero-fill a partial echo to the full echo that is symmetric about its ``center_sample``.

    A readout whose echo does not lie at ``samples // 2`` has more samples on
    one side of the echo than the other. Zeros are added on the shorter side,
    making a full echo of ``2 * max(center_sample, samples - center_sample)``
    samples. The zeros are recorded as discarded: ``discard_pre`` and
    ``discard_post`` grow by the zeros added at each end, and ``center_sample``
    becomes the centre of the full echo, so that the buffers place the acquired
    samples only. A readout already centred passes unchanged, as do navigator
    and noise readouts and a readout carrying a trajectory over more than one
    axis, which is not an echo along one line. An acquisition that states no
    ``center_sample`` is centred.

    This is Gadgetron's ``AsymmetricEchoAdjustROGadget``.

    Examples
    --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> acquisition = readout(np.ones((2, 8)), center_sample=2)
        >>> filled = recon.ZeroFillAsymmetricEcho()(acquisition, acquisition.data)
        >>> filled.shape, acquisition.discard_pre, acquisition.center_sample
        ((2, 12), 4, 6)
    """

    def __call__(self, acquisition: Any, data: np.ndarray) -> np.ndarray:
        if carries(acquisition, _OFF_GRID) or _off_line(acquisition):
            return data
        samples = data.shape[-1]
        centre = echo_centre(acquisition, samples)
        if centre == samples // 2:
            return data
        before = max(0, samples - 2 * centre)
        after = max(0, 2 * centre - samples)
        full = np.zeros((data.shape[0], before + samples + after), dtype=data.dtype)
        full[:, before : before + samples] = data
        pre, post = discards(acquisition)
        acquisition.discard_pre = pre + before
        acquisition.discard_post = post + after
        acquisition.center_sample = full.shape[-1] // 2
        return full


class RemoveReadoutOversampling(Gadget):
    """Crop each readout to the readout field of view of the reconstruction.

    The ratio of the field of view of the readout's encoding space to that of
    its reconstruction space is the oversampling. A readout of ``n`` samples is
    cropped to ``n / ratio`` samples in the image domain
    (:func:`bartorch.remove_readout_oversampling`); ``center_sample`` and the
    discards are divided by the ratio. The readout has to be a full echo with
    ``center_sample`` at ``samples // 2``, which :class:`ZeroFillAsymmetricEcho`
    makes of a partial one. Readouts of a space whose fields of view are equal
    or not stated pass unchanged, as do navigator and noise readouts.

    This is Gadgetron's ``RemoveROOversamplingGadget``. bartorch is imported
    when the first readout is cropped.

    Raises
    ------
    ValueError
        From a call, if a readout to be cropped is not a centred full echo.

    Examples
    --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> oversampled = NS(matrixSize=xyz(16, 4, 1), fieldOfView_mm=xyz(400.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=oversampled, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.RemoveReadoutOversampling()
        >>> gadget.startup(context)
        >>> acquisition = readout(np.ones((2, 16)), center_sample=8)
        >>> gadget(acquisition, acquisition.data).shape
        (2, 8)
    """

    def startup(self, context):
        """Read the readout oversampling of each encoding space from the header.

        The ratio is that of the encoded to the reconstructed field of view
        along the readout; 1 where either is not stated.

        Parameters
        ----------
        context : ReconContext
            The stream's scan context.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> def readout(samples, **fields):
        ...     acquisition = ismrmrd.Acquisition.from_array(samples.astype(np.complex64))
        ...     for name, value in fields.items():
        ...         setattr(acquisition, name, value)
        ...     return acquisition
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> oversampled = NS(matrixSize=xyz(16, 4, 1), fieldOfView_mm=xyz(400.0, 100.0, 5.0))
        >>> header = NS(
        ...     encoding=[NS(encodedSpace=oversampled, reconSpace=space)],
        ...     acquisitionSystemInformation=NS(receiverChannels=2),
        ... )
        >>> context = recon.ReconContext.offline(header)
        >>> rng = np.random.default_rng(0)
        >>> gadget = recon.RemoveReadoutOversampling()
        >>> gadget.startup(context)
        >>> gadget.oversampling
        [2.0]
        """
        super().startup(context)
        encodings = getattr(context.header, "encoding", None) or ()
        self.oversampling = [_oversampling(encoding) for encoding in encodings]

    def __call__(self, acquisition: Any, data: np.ndarray) -> np.ndarray:
        space = int(acquisition_label(acquisition, "encoding_space_ref", 0) or 0)
        ratio = self.oversampling[space] if space < len(self.oversampling) else 1.0
        if ratio <= 1.0 or carries(acquisition, _OFF_GRID):
            return data
        samples = data.shape[-1]
        centre = echo_centre(acquisition, samples)
        if centre != samples // 2:
            raise ValueError(
                f"a readout of {samples} samples with its echo at {centre} is not a "
                f"centred full echo, which removing the readout oversampling needs; "
                f"ZeroFillAsymmetricEcho completes a partial echo"
            )
        import torch
        from bartorch import remove_readout_oversampling

        target = max(1, round(samples / ratio))
        cropped = remove_readout_oversampling(
            torch.from_numpy(np.ascontiguousarray(data, dtype=np.complex64)),
            target,
            axis=-1,
        ).numpy()
        pre, post = discards(acquisition)
        acquisition.discard_pre = round(pre / ratio)
        acquisition.discard_post = round(post / ratio)
        acquisition.center_sample = target // 2
        return cropped


def _oversampling(encoding: Any) -> float:
    """Return the encoded to reconstructed field-of-view ratio along the readout; 1 where either is not stated."""

    def readout_fov(space: Any) -> float:
        fov = getattr(space, "fieldOfView_mm", None)
        return float(getattr(fov, "x", 0) or 0)

    encoded = readout_fov(getattr(encoding, "encodedSpace", None))
    recon = readout_fov(getattr(encoding, "reconSpace", None))
    return encoded / recon if encoded > 0 and recon > 0 else 1.0


def _kspace_centres(header: Any) -> dict[int, tuple[int | None, int | None]]:
    """Return the k-space centre line and, in a volume, partition of each Cartesian encoding space of ``header``."""
    if header is None or not getattr(header, "encoding", None):
        return {}
    from ..mrd._header import EncodingSpace

    centres = {}
    for space in EncodingSpace.all_from_header(header):
        if not space.cartesian:
            continue
        line = space.phase_center
        line = space.phase_encodes // 2 if line is None else line
        partition = None
        if space.partitions > 1:
            partition = space.partition_center
            partition = space.partitions // 2 if partition is None else partition
        centres[space.index] = (line, partition)
    return centres


def _slice_counts(header: Any) -> dict[int, int]:
    """Return the slices each encoding space of ``header`` states in its encoding limits; 1 where it states none."""
    encodings = getattr(header, "encoding", None) or () if header is not None else ()
    counts = {}
    for index, encoding in enumerate(encodings):
        limits = getattr(encoding, "encodingLimits", None)
        entry = getattr(limits, "slice", None) if limits is not None else None
        maximum = getattr(entry, "maximum", None) if entry is not None else None
        counts[index] = 1 if maximum is None else int(maximum) + 1
    return counts


def _off_line(acquisition: Any) -> bool:
    return int(acquisition_label(acquisition, "trajectory_dimensions", 0) or 0) > 1


def _dwell(acquisition: Any) -> float | None:
    """Return the dwell time of an acquisition in µs, ``None`` where it states none."""
    return float(acquisition_label(acquisition, "sample_time_us", 0) or 0) or None


def _whitening(
    readouts: list[np.ndarray], dwell_us: float | None, header: Any
) -> Whitening:
    """Return the whitening of noise readouts ``(coils, samples)`` sampled with ``dwell_us``, a dwell of 0 or ``None`` stating none."""
    import torch
    from bartorch import tools

    noise = np.concatenate(readouts, axis=1)
    coils, samples = noise.shape
    if samples <= coils:
        raise ValueError(
            f"{samples} noise samples cannot give the covariance of {coils} "
            f"channels; it takes more samples than channels"
        )
    noise = torch.from_numpy(np.ascontiguousarray(noise, dtype=np.complex64))
    noise = noise.reshape(coils, 1, 1, samples)
    _, matrix = tools.whiten(noise[..., :1], noise, return_matrix=True)
    matrix = matrix.numpy()[:, :, 0, 0, 0]
    labels = coil_labels(header)
    dwell_us = float(dwell_us) if dwell_us else None
    return Whitening(matrix, labels, dwell_us, digest(matrix, labels, dwell_us))


def _whitened(whitening: Whitening, acquisition: Any, data: np.ndarray) -> np.ndarray:
    """Return ``(coils, samples)`` readout ``data`` multiplied by the whitening matrix, scaled for the dwell time."""
    coils = whitening.matrix.shape[0]
    if data.shape[0] != coils:
        raise ValueError(
            f"a readout of {data.shape[0]} channels cannot be whitened by a "
            f"matrix of {coils}"
        )
    dwell = _dwell(acquisition)
    scale = 1.0
    if dwell is not None and whitening.dwell_us is not None:
        scale = float(np.sqrt(dwell / whitening.dwell_us))
    return (scale * whitening.matrix).astype(data.dtype, copy=False) @ data
