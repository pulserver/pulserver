"""Coil sensitivities of a reconstruction unit, and the compression of its receive channels."""

from __future__ import annotations

__all__ = [
    "CoilCompression",
    "CoilSensitivities",
    "MissingCalibration",
    "coil_maps",
    "volume_coil_maps",
]

import copy
import dataclasses
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from ._buffers import ReconBuffer, ReconData
from .plugin import COIL_SENSITIVITIES, ReconContext

_log = logging.getLogger("pulserver.recon")

#: The placement axes the calibration k-space of a unit may vary along.
_ENCODED = ("partition", "phase_encode")


def _field_matches(name: str, stored: Any, requested: Any) -> bool:
    continuous = {
        "geometry.table_position",
        "geometry.position",
        "geometry.read_dir",
        "geometry.phase_dir",
        "geometry.slice_dir",
        "geometry.fov",
        "geometry.extent",
    }
    if name in continuous and stored is not None and requested is not None:
        return np.shape(stored) == np.shape(requested) and bool(
            np.allclose(stored, requested, rtol=0, atol=1e-6)
        )
    return stored == requested


class MissingCalibration(RuntimeError):
    """No source holds a calibration the stream can use.

    The message names each source consulted and why it was rejected.

    Examples
    --------
    >>> import pulserver.recon as recon
    >>> issubclass(recon.MissingCalibration, RuntimeError)
    True
    """


@dataclass(frozen=True, eq=False)
class Whitening:
    """The matrix a :class:`~pulserver.recon.Prewhiten` multiplies the channels of a readout by.

    ``matrix`` ``W``, ``(coils, coils)``, satisfies ``W Ψ W^H = I`` for the
    covariance ``Ψ`` of noise sampled with dwell time ``dwell_us``, in µs;
    ``None`` where the noise readouts stated none. ``coils`` are the receive
    coil labels of the header in channel order, and ``id`` identifies the
    matrix.
    """

    matrix: np.ndarray
    coils: tuple[str, ...]
    dwell_us: float | None
    id: str


@dataclass(frozen=True, eq=False)
class Basis:
    """The basis a :class:`CoilCompression` projects the channels of k-space onto.

    ``matrix`` is the unitary ``(coils, coils)`` matrix ``bartorch.tools.cc``
    returns, of which ``n_virtual`` virtual channels are kept; ``id``
    identifies the basis. A geometric basis (``geometric_basis_of``) is
    ``(readout, n_virtual, coils)``: the projection onto the virtual channels
    at each position along the readout, in image order.
    """

    matrix: np.ndarray
    n_virtual: int
    id: str


@dataclass(frozen=True, eq=False)
class CoilSensitivities:
    """Receive coil sensitivity maps, with what they were estimated from.

    Maps stored in the stream serve only data with the coils, prewhitening,
    compression and geometry of the calibration data they were estimated
    from; :meth:`incompatibility` states the comparison. Maps stored in the
    exam also serve data at another position, orientation or grid, resliced
    onto it, and data compressed by a basis of its own when they were
    estimated from uncompressed channels; :func:`coil_maps` states when.

    Attributes
    ----------
    maps : ndarray
        ``(coils, [z,] y, x)`` complex64, one set of sensitivities on the grid
        of the calibration k-space, as the estimate returned them. The channels
        are those of the data after compression, when it was compressed.
    coils : tuple of str
        Receive coil labels of the header in channel order,
        ``acquisitionSystemInformation.coilLabel`` by ``coilNumber``; the
        channel indices where the header states none.
    noise : str or None
        Identifier of the prewhitening the calibration data went through;
        ``None`` when it was not whitened.
    basis : str or None
        Identifier of the compression basis the calibration data was
        projected onto; ``None`` when it was not compressed.
    geometry : dict
        Where the maps are defined, by component: ``frame_of_reference``
        (header ``measurementInformation.frameOfReferenceUID``);
        ``table_position``, ``position`` in mm, and ``read_dir``,
        ``phase_dir`` and ``slice_dir`` of the calibration k-space's reference
        acquisition; ``fov`` in metres and ``matrix`` of the reconstruction
        space, ordered as ``(z,) y, x``; ``grid``, the shape of the voxel
        axes of ``maps``; and ``extent``, the size of that grid in mm as
        ``(z, y, x)``, ``z`` the slice thickness for a plane. A component the
        header or acquisition does not state is ``None``.
    method : str
        The estimate that produced the maps.
    source : str or None
        ``measurementID`` of the series that measured them.
    """

    maps: np.ndarray
    coils: tuple[str, ...]
    noise: str | None
    basis: str | None
    geometry: dict[str, Any]
    method: str
    source: str | None

    def incompatibility(self, data: ReconData, context: ReconContext) -> str | None:
        """Return why the maps cannot serve a unit, or ``None`` when they can.

        Each field is compared for equality, in this order: ``coils`` with the
        labels of the context's header, ``noise`` with the prewhitening in
        ``context.noise``, ``basis`` with the compression in
        ``context.coil_compression``, then each component of ``geometry`` with
        that of the unit's imaging k-space, or of its calibration k-space where
        it holds no imaging data. Continuous geometry fields admit an absolute
        tolerance of 1e-6 (mm for positions and extents, dimensionless for
        direction cosines); identifiers and matrix sizes must match exactly.

        Returns
        -------
        str or None
            The first field that differs, with the stored value and the
            unit's.
        """
        buffer = data.data if data.data is not None else data.ref
        if buffer is None:
            return "the unit holds no k-space, so its geometry is not known"
        wanted = _geometry(context.header, buffer)
        fields = (
            ("coils", self.coils, coil_labels(context.header)),
            ("noise", self.noise, _id(context.noise)),
            ("basis", self.basis, _id(context.coil_compression)),
            *(
                (f"geometry.{name}", stored, wanted.get(name))
                for name, stored in self.geometry.items()
            ),
        )
        for name, stored, requested in fields:
            if not _field_matches(name, stored, requested):
                return f"{name} differs: stored {stored!r}, this unit {requested!r}"
        return None


def coil_maps(
    context: ReconContext,
    data: ReconData,
    *,
    estimate: Any,
    required: bool = True,
) -> Any:
    """Return the coil sensitivities of a unit from the first source that has them.

    The sources, in order:

    1. The unit's calibration k-space, ``data.ref``: the maps are estimated
       from it and stored in ``context.coil_maps`` under the unit's slice
       counter, or under ``(slice, set)`` where its set counter is not 0,
       replacing the maps stored there.
    2. ``context.coil_maps`` for the unit's slice and set, then for its slice.
       A FLEET calibration reads its lines in each phase-encode polarity, set
       0 forward and set 1 reversed, as the EPI it calibrates reads its
       images, so each polarity is unfolded by maps distorted as it is.
    3. The exam's ``COIL_SENSITIVITIES``, as a calibration series stored them.

    Maps of the stream serve only where
    ``CoilSensitivities.incompatibility`` finds nothing. Maps of the exam
    serve a unit with the same coils, prewhitening, frame of reference and
    table position; on another grid, position or orientation they are
    resliced onto the unit's grid from the two geometries,
    :func:`bartorch.tools.reslice`, and refused where the unit's grid reaches
    outside theirs. Maps estimated from uncompressed channels are projected
    onto the unit's compression basis, as its k-space was. The location is the
    slice counter, not the encoding space, so maps estimated from a
    calibration unit in an encoding space of its own serve the imaging units
    of its slice.

    Maps estimated from a unit's calibration readouts are logged at ``INFO``,
    with the lines and the time they took; maps stored in the stream or the
    exam that serve a unit are logged at ``DEBUG``.

    Parameters
    ----------
    context : ReconContext
        Scan context.
    data : ReconData
        The unit that needs maps; ``data.counters["slice"]`` is its slice,
        0 when the unit has no such counter.
    estimate : callable
        ``estimate(kspace) -> maps``, such as :func:`bartorch.apps.nlinv_maps`.
        ``kspace`` is the calibration k-space of the unit as a torch tensor
        ``(coils, [z,] y, x)`` on the host, zero outside the lines it holds, on
        the grid of its encoding space; ``maps`` are the sensitivities on the
        same grid.
    required : bool, default=True
        Return ``None``, rather than raise, when no source has usable maps.

    Returns
    -------
    torch.Tensor or None
        A copy of the maps ``(coils, [z,] y, x)``, complex64, on the host.

    Raises
    ------
    MissingCalibration
        If no source has usable maps and ``required`` is true. The message
        names each source and why it was rejected.
    ValueError
        If the unit's calibration k-space is of a non-Cartesian space, varies
        along an axis other than the partition and phase-encode axes, or the
        estimate returns maps on another grid than it was given.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from types import SimpleNamespace as NS
    >>> import pulserver.mrd as mrd
    >>> import pulserver.recon as recon
    >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
    >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
    >>> header = NS(
    ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
    ...     acquisitionSystemInformation=NS(receiverChannels=4),
    ... )
    >>> context = recon.ReconContext.offline(header)
    >>> bucket = mrd.AcquisitionBucket.from_arrays(
    ...     np.ones((4, 4, 8), dtype=np.complex64),
    ...     labels={"kspace_encode_step_1": np.arange(4)},
    ... )
    >>> buffer = recon.ReconBuffer(mrd.EncodingSpace.all_from_header(header)[0])
    >>> for acquisition in bucket.acquisitions:
    ...     buffer.add(acquisition)
    >>> unit = recon.ReconData("imaging", data=buffer, ref=buffer)
    >>> maps = recon.coil_maps(
    ...     context, unit, estimate=lambda kspace: torch.ones_like(kspace)
    ... )
    >>> tuple(maps.shape)
    (4, 4, 8)
    >>> later = recon.ReconData("imaging", data=buffer)
    >>> tuple(recon.coil_maps(context, later, estimate=None).shape)
    (4, 4, 8)
    """
    import torch

    location = int(data.counters.get("slice", 0))
    polarity = int(data.counters.get("set", 0))
    own = (location, polarity) if polarity else location
    found: CoilSensitivities | None = None
    rejected: list[str] = []

    if data.ref is None:
        rejected.append("this unit: it holds no calibration readouts")
        if polarity and own in context.coil_maps:
            found = _usable(
                context.coil_maps[own],
                f"this series, slice {location}, set {polarity}",
                data,
                context,
                rejected,
            )
        if found is None:
            found = _usable(
                context.coil_maps.get(location),
                f"this series, slice {location}",
                data,
                context,
                rejected,
            )
        if found is not None:
            _log.debug(
                "slice %d takes the coil sensitivities its calibration stored (%s)",
                location,
                found.method,
            )
    else:
        start = time.perf_counter()
        found = _estimated(context, data.ref, estimate)
        context.coil_maps[own] = found
        _log.info(
            "coil sensitivities of slice %d, set %d, estimated by %s from %d "
            "calibration readouts of encoding space %d, maps %s, in %.1f s",
            location,
            polarity,
            found.method,
            int(data.ref.mask.any(axis=-1).sum()),
            data.ref.space.index,
            tuple(found.maps.shape),
            time.perf_counter() - start,
        )
    if found is not None:
        return torch.tensor(found.maps)
    maps = _fitted(context.exam.get(COIL_SENSITIVITIES), data, context, rejected)
    if maps is not None:
        _log.debug("slice %d takes the coil sensitivities the exam stored", location)
        return torch.tensor(maps)

    if not required:
        return None
    raise MissingCalibration(
        f"no coil sensitivities for slice {location}; sources consulted:\n  "
        + "\n  ".join(rejected)
    )


def volume_coil_maps(
    context: ReconContext, units: list[ReconData], *, estimate: Any
) -> None:
    """Estimate one set of coil sensitivities for the slices of a stack, and store each slice's in the stream.

    ``units`` are the calibration units of the slices of one stack, each
    holding its slice's calibration k-space ``data.ref`` and no imaging
    readouts, all with one set counter and one grid. Their k-spaces, zero-filled
    onto the grid of their space as :func:`coil_maps` takes them, are stacked
    in the order of the slice positions along the slice direction, Fourier
    transformed along that order, and given to ``estimate`` as one volume
    ``(coils, slices, y, x)``. The maps it returns are smooth across the
    stack, and the sensitivities of each slice, its plane of them, are stored
    in ``context.coil_maps`` as :func:`coil_maps` stores those of one slice:
    under the slice counter, or under ``(slice, set)`` where the set is not 0.
    A stack of one slice is estimated as :func:`coil_maps` estimates it.

    Raises
    ------
    ValueError
        If a unit holds imaging readouts or no calibration readouts, the units
        do not share one set and one grid, or the estimate returns maps on
        another grid than it was given.
    """
    import torch

    if not units:
        return
    if any(unit.data is not None or unit.ref is None for unit in units):
        raise ValueError(
            "volume_coil_maps takes calibration units: calibration readouts and "
            "no imaging readouts"
        )
    sets = {int(unit.counters.get("set", 0)) for unit in units}
    grids = {_grid(unit.ref) for unit in units}
    if len(sets) > 1 or len(grids) > 1:
        raise ValueError(
            f"the calibration units span sets {sorted(sets)} and grids "
            f"{sorted(grids)}; one stack shares one set and one grid"
        )
    (polarity,) = sets
    start = time.perf_counter()
    method = _method(estimate)
    if len(units) == 1:
        (unit,) = units
        location = int(unit.counters.get("slice", 0))
        context.coil_maps[(location, polarity) if polarity else location] = _estimated(
            context, unit.ref, estimate
        )
        return

    def along_slice(unit: ReconData) -> float:
        reference = unit.ref.reference
        position = np.asarray(getattr(reference, "position", (0, 0, 0)), float)
        normal = np.asarray(getattr(reference, "slice_dir", (0, 0, 1)), float)
        return float(position @ normal)

    units = sorted(units, key=along_slice)
    planes = [_zero_filled(unit.ref) for unit in units]
    stack = np.stack(planes, axis=1)
    from bartorch import fft

    kspace = fft(torch.from_numpy(stack), (1,), unitary=True)
    maps = estimate(kspace.contiguous().to(_device(context)))
    maps = np.asarray(maps.detach().cpu().numpy(), dtype=np.complex64)
    if maps.shape != stack.shape:
        raise ValueError(
            f"the estimate returned maps of shape {maps.shape} for k-space of "
            f"shape {stack.shape}"
        )
    measurement = getattr(context.header, "measurementInformation", None)
    source = getattr(measurement, "measurementID", None)
    for index, unit in enumerate(units):
        location = int(unit.counters.get("slice", 0))
        context.coil_maps[(location, polarity) if polarity else location] = (
            CoilSensitivities(
                maps=np.ascontiguousarray(maps[:, index]),
                coils=coil_labels(context.header),
                noise=_id(context.noise),
                basis=_id(context.coil_compression),
                geometry=_geometry(context.header, unit.ref),
                method=f"{method} over a stack of {len(units)} slices",
                source=None if source is None else str(source),
            )
        )
    _log.info(
        "coil sensitivities of %d slices, set %d, estimated together by %s as "
        "one volume %s, in %.1f s",
        len(units),
        polarity,
        method,
        tuple(stack.shape),
        time.perf_counter() - start,
    )


class CoilCompression:
    """Reduce the receive channels of a unit's k-space to virtual channels.

    Each slice location has a basis of its own, estimated from the first unit
    of that location and applied to every later unit of it, so a slice keeps
    the channels that see it whatever slice the stream opens with. With
    ``by_slice`` false the stream has one basis for every location: that of
    the first unit. A basis consists of
    the eigenvectors of the channel covariance over every placed sample of
    the calibration k-space, or of the imaging k-space where there is no
    calibration data (:func:`bartorch.tools.cc`), of which the ``n_virtual``
    with the largest eigenvalues are kept: the virtual channels are
    uncorrelated and ordered by decreasing power.
    :func:`bartorch.tools.ccapply` projects the k-space of ``data.data`` and
    ``data.ref`` onto it. The bases are stored in
    ``context.coil_compressions`` by location (``None`` for the stream's
    one), and the basis applied last in ``context.coil_compression``, which
    :func:`coil_maps` records with the maps it estimates and which only units
    compressed by the same basis reuse: compress a unit before asking for its
    maps.

    The returned unit holds new buffers with ``n_virtual`` channels, and shares
    its ``counters`` and ``acquisitions`` with the unit it was made from. The
    basis and the projection are computed on the host. bartorch is imported
    when a unit is compressed.

    Corresponds to Gadgetron's ``GenericReconEigenChannelGadget``, its basis
    computed per slice.

    Parameters
    ----------
    n_virtual : int
        Virtual channels kept, at most the number of channels of the units.
    by_slice : bool, default=True
        Estimate a basis per slice location rather than one for the stream.

    Examples
    --------
    >>> import numpy as np
    >>> import torch
    >>> from types import SimpleNamespace as NS
    >>> import pulserver.mrd as mrd
    >>> import pulserver.recon as recon
    >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
    >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
    >>> header = NS(
    ...     encoding=[NS(encodedSpace=space, reconSpace=space)],
    ...     acquisitionSystemInformation=NS(receiverChannels=4),
    ... )
    >>> context = recon.ReconContext.offline(header)
    >>> bucket = mrd.AcquisitionBucket.from_arrays(
    ...     np.ones((4, 4, 8), dtype=np.complex64),
    ...     labels={"kspace_encode_step_1": np.arange(4)},
    ... )
    >>> buffer = recon.ReconBuffer(mrd.EncodingSpace.all_from_header(header)[0])
    >>> for acquisition in bucket.acquisitions:
    ...     buffer.add(acquisition)
    >>> unit = recon.ReconData("imaging", data=buffer, ref=buffer)
    >>> compressed = recon.CoilCompression(2)(context, unit)
    >>> compressed.data.kspace.shape
    (2, 4, 8)
    >>> context.coil_compression.n_virtual
    2
    """

    def __init__(self, n_virtual: int, *, by_slice: bool = True) -> None:
        if n_virtual < 1:
            raise ValueError(f"n_virtual is {n_virtual}; it has to be at least 1")
        self.n_virtual = int(n_virtual)
        self.by_slice = bool(by_slice)

    def __call__(self, context: ReconContext, data: ReconData) -> ReconData:
        """Return ``data`` with its k-space projected onto the basis of its location.

        Raises
        ------
        ValueError
            If the stream's bases were made for another ``n_virtual`` or
            another number of channels, or the unit that has to give the basis
            holds no k-space.
        """
        for stored in context.coil_compressions.values():
            if stored.n_virtual != self.n_virtual:
                raise ValueError(
                    f"the stream's basis keeps {stored.n_virtual} virtual channels, "
                    f"not the {self.n_virtual} this step keeps"
                )
        key = int(data.counters.get("slice", 0)) if self.by_slice else None
        basis = context.coil_compressions.get(key)
        if basis is None:
            source = data.ref if data.ref is not None else data.data
            if source is None:
                raise ValueError("a unit with no k-space cannot give the basis")
            basis = _basis(source, self.n_virtual)
            context.coil_compressions[key] = basis
        context.coil_compression = basis
        return dataclasses.replace(
            data,
            data=_compressed(data.data, basis),
            ref=_compressed(data.ref, basis),
        )


def coil_labels(header: Any) -> tuple[str, ...]:
    """Return the receive coil labels of a header in channel order.

    ``acquisitionSystemInformation.coilLabel`` ordered by ``coilNumber``; the
    channel indices up to ``receiverChannels`` where it has none.
    """
    system = getattr(header, "acquisitionSystemInformation", None)
    labels = getattr(system, "coilLabel", None) or ()
    if labels:
        ordered = sorted(
            labels, key=lambda label: int(getattr(label, "coilNumber", 0) or 0)
        )
        return tuple(str(getattr(label, "coilName", "")) for label in ordered)
    return tuple(str(index) for index in range(_channels(system)))


def digest(*parts: Any) -> str:
    """Return a 12-digit hexadecimal identifier of arrays and values."""
    state = hashlib.sha256()
    for part in parts:
        if isinstance(part, np.ndarray):
            state.update(np.ascontiguousarray(part).tobytes())
        else:
            state.update(repr(part).encode())
    return state.hexdigest()[:12]


def _channels(system: Any) -> int:
    return int(getattr(system, "receiverChannels", 0) or 0)


def _id(state: Any) -> str | None:
    return None if state is None else state.id


def _grid(buffer: ReconBuffer) -> tuple[int, ...]:
    """Return the shape of the voxel axes of the image the whole k-space of ``buffer``'s space makes."""
    extents = dict(buffer.space.extents)
    return (
        *(extents[name] for name in _ENCODED if extents[name] > 1),
        buffer.kspace.shape[-1],
    )


def _geometry(header: Any, buffer: ReconBuffer) -> dict[str, Any]:
    reference = buffer.reference

    def stated(name: str) -> tuple[float, ...] | None:
        value = getattr(reference, name, None)
        return None if value is None else tuple(float(item) for item in value)

    measurement = getattr(header, "measurementInformation", None)
    return {
        "frame_of_reference": getattr(measurement, "frameOfReferenceUID", None),
        "table_position": stated("patient_table_position"),
        "position": stated("position"),
        "read_dir": stated("read_dir"),
        "phase_dir": stated("phase_dir"),
        "slice_dir": stated("slice_dir"),
        "fov": buffer.space.recon_fov,
        "matrix": buffer.space.recon_matrix,
        "grid": _grid(buffer),
        "extent": _extent(header, buffer),
    }


def _extent(header: Any, buffer: ReconBuffer) -> tuple[float, float, float] | None:
    """Return the size in mm of the grid of :func:`_grid` as ``(z, y, x)``, from the encoded space.

    ``z`` is the slice thickness for a grid of one plane. ``None`` when the
    header states no encoded field of view.
    """
    encodings = getattr(header, "encoding", None) or ()
    if buffer.space.index >= len(encodings):
        return None
    encoded = encodings[buffer.space.index].encodedSpace
    fov = getattr(encoded, "fieldOfView_mm", None)
    if fov is None:
        return None
    matrix = encoded.matrixSize
    shape = (1, 1, *_grid(buffer))[-3:]
    counts = (int(matrix.z), int(matrix.y), int(matrix.x))
    sizes = (float(fov.z), float(fov.y), float(fov.x))
    return tuple(
        size if n == 1 else size * n / max(count, 1)
        for size, n, count in zip(sizes, shape, counts, strict=True)
    )


def _method(estimate: Any) -> str:
    function = getattr(estimate, "func", estimate)
    name = getattr(function, "__name__", type(function).__name__)
    keywords = getattr(estimate, "keywords", None) or {}
    options = ", ".join(f"{key}={value!r}" for key, value in keywords.items())
    return f"{name}({options})" if options else name


def _zero_filled(ref: ReconBuffer) -> np.ndarray:
    """Return a unit's calibration k-space zero-filled onto the grid of its space, ``(coils, *grid)``."""
    space = ref.space
    if not space.cartesian:
        raise ValueError(
            f"encoding space {space.index} is not Cartesian, and coil_maps estimates "
            "maps from the calibration k-space of a Cartesian space only"
        )
    calibration = ref.kspace
    placement = ref.axes[1:-1]
    if "average" in placement:
        calibration = calibration.mean(axis=ref.axes.index("average"))
        placement = tuple(name for name in placement if name != "average")
    other = [name for name in placement if name not in _ENCODED]
    if other:
        raise ValueError(
            f"the calibration k-space of encoding space {space.index} varies along "
            f"{other}, and coil_maps estimates one set of maps from a k-space "
            "that varies along the partition and phase-encode axes only"
        )
    grid = _grid(ref)
    kspace = np.zeros((ref.coils, *grid), dtype=np.complex64)
    lines = tuple(
        slice(ref.origin[name], ref.origin[name] + size)
        for name, size in zip(placement, calibration.shape[1:-1], strict=True)
    )
    kspace[(slice(None), *lines, slice(None))] = calibration
    return kspace


def _device(context: ReconContext) -> str:
    """Return the device the stream reconstructs on, where its calibration is fitted; ``'cpu'`` when it names none."""
    return getattr(context, "device", None) or "cpu"


def _estimated(
    context: ReconContext, ref: ReconBuffer, estimate: Any
) -> CoilSensitivities:
    """Estimate maps from a unit's calibration k-space, zero-filled onto the grid of its space."""
    import torch

    kspace = _zero_filled(ref)
    maps = estimate(torch.from_numpy(kspace).to(_device(context)))
    maps = np.asarray(maps.detach().cpu().numpy(), dtype=np.complex64)
    if maps.shape != kspace.shape:
        raise ValueError(
            f"the estimate returned maps of shape {maps.shape} for k-space of "
            f"shape {kspace.shape}"
        )
    measurement = getattr(context.header, "measurementInformation", None)
    source = getattr(measurement, "measurementID", None)
    return CoilSensitivities(
        maps=maps,
        coils=coil_labels(context.header),
        noise=_id(context.noise),
        basis=_id(context.coil_compression),
        geometry=_geometry(context.header, ref),
        method=_method(estimate),
        source=None if source is None else str(source),
    )


def _usable(
    stored: Any,
    where: str,
    data: ReconData,
    context: ReconContext,
    rejected: list[str],
) -> CoilSensitivities | None:
    """Return ``stored`` if it serves ``data``, else record why it does not."""
    if stored is None:
        rejected.append(f"{where}: no maps stored")
        return None
    if not isinstance(stored, CoilSensitivities):
        rejected.append(
            f"{where}: holds a {type(stored).__name__}, not CoilSensitivities"
        )
        return None
    reason = stored.incompatibility(data, context)
    if reason is None:
        return stored
    origin = (
        f"measurement {stored.source}" if stored.source else "an unnamed measurement"
    )
    rejected.append(f"{where}: {reason} (estimated by {stored.method} from {origin})")
    return None


#: Components of :attr:`CoilSensitivities.geometry` that place the maps on a
#: grid; maps of the exam that differ only in these are resliced.
_PLACEMENT = ("position", "read_dir", "phase_dir", "slice_dir", "grid", "extent")


def _fitted(
    stored: Any,
    data: ReconData,
    context: ReconContext,
    rejected: list[str],
) -> np.ndarray | None:
    """Return the exam's maps on the grid and channels of ``data``, else record why they do not serve it."""
    where = "this exam"
    if stored is None:
        rejected.append(f"{where}: no maps stored")
        return None
    if not isinstance(stored, CoilSensitivities):
        rejected.append(
            f"{where}: holds a {type(stored).__name__}, not CoilSensitivities"
        )
        return None
    origin = (
        f"measurement {stored.source}" if stored.source else "an unnamed measurement"
    )
    buffer = data.data if data.data is not None else data.ref
    if buffer is None:
        rejected.append(
            f"{where}: the unit holds no k-space, so its geometry is not known"
        )
        return None
    wanted = _geometry(context.header, buffer)
    basis = context.coil_compression
    project = stored.basis is None and basis is not None
    fields = (
        ("coils", stored.coils, coil_labels(context.header)),
        ("noise", stored.noise, _id(context.noise)),
        *(() if project else (("basis", stored.basis, _id(basis)),)),
        *(
            (f"geometry.{name}", stored.geometry.get(name), wanted.get(name))
            for name in ("frame_of_reference", "table_position")
        ),
    )
    for name, value, requested in fields:
        if not _field_matches(name, value, requested):
            rejected.append(
                f"{where}: {name} differs: stored {value!r}, this unit "
                f"{requested!r} (estimated by {stored.method} from {origin})"
            )
            return None

    maps = stored.maps
    if any(
        not _field_matches(
            f"geometry.{name}", stored.geometry.get(name), wanted.get(name)
        )
        for name in _PLACEMENT
    ):
        source, target = _placement(stored.geometry), _placement(wanted)
        if source is None or target is None:
            rejected.append(
                f"{where}: the geometry of the maps or of this unit is not fully "
                f"stated, so the maps cannot be resliced (estimated by "
                f"{stored.method} from {origin})"
            )
            return None
        from bartorch.tools import reslice

        planes = (1, 1, *stored.geometry["grid"])[-3:]
        maps = reslice(
            maps.reshape(maps.shape[0], *planes), source, target, fill=float("nan")
        )
        maps = maps.reshape(maps.shape[0], *wanted["grid"])
        if np.isnan(maps).any():
            rejected.append(
                f"{where}: this unit's grid reaches outside the calibration "
                f"volume (estimated by {stored.method} from {origin})"
            )
            return None
    if project:
        maps = _projected(np.asarray(maps, dtype=np.complex64), basis)
    return np.asarray(maps, dtype=np.complex64)


def _placement(geometry: dict[str, Any]) -> dict[str, tuple] | None:
    """Return the grid of a :attr:`CoilSensitivities.geometry` as :func:`bartorch.tools.reslice` reads it.

    ``None`` when a component it needs is not stated.
    """
    if any(geometry.get(name) is None for name in _PLACEMENT):
        return None
    if any(not np.any(geometry[name]) for name in _PLACEMENT[1:4]):
        return None
    shape = (1, 1, *geometry["grid"])[-3:]
    extent = geometry["extent"]
    return {
        **{name: geometry[name] for name in _PLACEMENT[:4]},
        "field_of_view": tuple(float(v) for v in extent[::-1]),
        "matrix_size": tuple(int(n) for n in shape[::-1]),
    }


def _projected(maps: np.ndarray, basis: Basis) -> np.ndarray:
    """Return maps of the physical channels on the virtual channels of ``basis``, as k-space is projected."""
    import torch
    from bartorch import tools

    coils = maps.shape[0]
    if coils != basis.matrix.shape[-1]:
        raise ValueError(
            f"{coils} channels cannot be projected onto a basis of "
            f"{basis.matrix.shape[-1]}"
        )
    if basis.matrix.ndim == 3:
        return np.einsum("xvc,c...x->v...x", basis.matrix, maps).astype(np.complex64)
    virtual = tools.ccapply(
        torch.from_numpy(np.ascontiguousarray(maps)).reshape(coils, -1, 1, 1),
        torch.from_numpy(basis.matrix).reshape(coils, coils, 1, 1, 1),
        channels=basis.n_virtual,
        svd=True,
    )
    return virtual.cpu().numpy().reshape(basis.n_virtual, *maps.shape[1:])


def _basis(buffer: ReconBuffer, n_virtual: int) -> Basis:
    return basis_of(buffer.kspace[:, buffer.mask], n_virtual)


def basis_of(samples: np.ndarray, n_virtual: int) -> Basis:
    """Return the basis of the ``n_virtual`` strongest virtual channels of ``(coils, n)`` samples (:func:`bartorch.tools.cc`)."""
    import torch
    from bartorch import tools

    coils = samples.shape[0]
    if n_virtual > coils:
        raise ValueError(f"cannot keep {n_virtual} virtual channels of {coils}")
    samples = np.ascontiguousarray(samples, dtype=np.complex64)
    matrix = tools.cc(
        torch.from_numpy(samples).reshape(coils, -1, 1, 1),
        channels=n_virtual,
        matrix=True,
        all_data=True,
        svd=True,
    )
    matrix = matrix.cpu().numpy()[:, :, 0, 0, 0]
    return Basis(matrix, n_virtual, digest(matrix[:, :n_virtual], n_virtual))


class OnGrid(np.ndarray):
    """A readout a geometric projection returned on its readout grid rather than on its own samples.

    The gadget that takes readouts onto the grid passes one on unchanged
    (:class:`numpy.ndarray` view of the same values).
    """


def projected_readout(
    data: np.ndarray, basis: Basis, grid: tuple | None = None
) -> np.ndarray:
    """Return a ``(coils, samples)`` readout on the virtual channels of ``basis``, by :func:`bartorch.tools.ccapply_readout` for an SVD basis.

    A geometric basis acts at each position along the readout: the readout is
    taken onto its grid by ``grid``, ``(matrix, reverse[, on_grid])`` with
    ``data @ matrix`` the readout on a grid of the basis's length, run
    backwards where ``reverse`` (the readout as sampled where ``grid`` is
    ``None``), projected position by position, and returned to its own
    samples through the pseudo-inverse of ``matrix``, so that taking the
    result onto the grid gives the projected grid readout. With ``on_grid``
    it is returned on the grid instead, ``data @ matrix`` of the virtual
    channels, as an :class:`OnGrid` array.

    Raises
    ------
    ValueError
        If a geometric basis has another length than the readout's grid.
    """
    if basis.matrix.ndim == 2:
        import torch
        from bartorch import tools

        virtual = tools.ccapply_readout(
            torch.from_numpy(np.ascontiguousarray(data)),
            torch.from_numpy(basis.matrix),
            channels=basis.n_virtual,
        )
        return virtual.numpy().astype(data.dtype, copy=False)
    matrix, reverse, on_grid = _grid_of(grid)
    columns = basis.matrix.shape[0]
    if (data.shape[-1] if matrix is None else matrix.shape[-1]) != columns:
        raise ValueError(
            f"a readout of "
            f"{data.shape[-1] if matrix is None else matrix.shape[-1]} grid "
            f"points cannot be projected onto a geometric basis of {columns}"
        )
    into, out_of = _grid_transforms(matrix, reverse, columns, on_grid)
    hybrid = data.astype(np.complex64, copy=False) @ into
    virtual = np.einsum("xvc,cx->vx", basis.matrix, hybrid) @ out_of
    virtual = virtual.astype(data.dtype, copy=False)
    return virtual.view(OnGrid) if on_grid else virtual


def _grid_of(grid: tuple | None) -> tuple:
    """Return ``(matrix, reverse, on_grid)`` of a readout's grid, ``on_grid`` only where it has a matrix."""
    if grid is None:
        return None, False, False
    matrix, reverse, *rest = grid
    return matrix, bool(reverse), bool(rest and rest[0]) and matrix is not None


def projected_readouts(
    readouts: list[np.ndarray],
    basis: Basis,
    grids: list[tuple | None] | None = None,
    device: Any = None,
) -> list[np.ndarray]:
    """Return ``(coils, samples)`` readouts on the virtual channels of ``basis``, as :func:`projected_readout` gives each, projected together on ``device``.

    Readouts that share their shape and their grid, ``grids[i]`` as
    :func:`projected_readout` takes it, are stacked and projected by one
    batched product (``None``: the host); an SVD basis is applied by
    :func:`bartorch.tools.ccapply_readout`. The results are host arrays in the
    order of ``readouts``.

    Raises
    ------
    ValueError
        If a geometric basis has another length than a readout's grid.
    """
    import torch
    from bartorch import tools

    grids = [None] * len(readouts) if grids is None else grids
    on = torch.device("cpu") if device is None else torch.device(device)
    groups: dict[tuple, list[int]] = {}
    for index, (data, grid) in enumerate(zip(readouts, grids, strict=True)):
        matrix, reverse, on_grid = _grid_of(grid)
        key = (data.shape, data.dtype.str, id(matrix), reverse, on_grid)
        groups.setdefault(key, []).append(index)
    projected: list[Any] = [None] * len(readouts)
    for indices in groups.values():
        first = readouts[indices[0]]
        stacked = torch.from_numpy(
            np.stack([readouts[i] for i in indices]).astype(np.complex64, copy=False)
        ).to(on)
        if basis.matrix.ndim == 2:
            virtual = tools.ccapply_readout(
                stacked.transpose(0, 1),
                _on_device(basis.matrix, on),
                channels=basis.n_virtual,
            ).transpose(0, 1)
        else:
            matrix, reverse, on_grid = _grid_of(grids[indices[0]])
            columns = basis.matrix.shape[0]
            length = first.shape[-1] if matrix is None else matrix.shape[-1]
            if length != columns:
                raise ValueError(
                    f"a readout of {length} grid points cannot be projected onto a "
                    f"geometric basis of {columns}"
                )
            into, out_of = _grid_transforms(matrix, reverse, columns, on_grid)
            hybrid = stacked @ _on_device(into, on)
            virtual = torch.einsum(
                "xvc,bcx->bvx", _on_device(basis.matrix, on), hybrid
            ) @ _on_device(out_of, on)
        result = virtual.contiguous().cpu().numpy().astype(first.dtype, copy=False)
        on_grid = basis.matrix.ndim != 2 and _grid_of(grids[indices[0]])[2]
        for row, index in enumerate(indices):
            projected[index] = result[row].view(OnGrid) if on_grid else result[row]
    return projected


_ON_DEVICE: dict[tuple, tuple] = {}


def _on_device(array: np.ndarray, device: Any) -> Any:
    """Return ``array`` as a complex64 tensor on ``device``, copied once for as long as ``array`` is kept."""
    import torch

    key = (id(array), str(device))
    held = _ON_DEVICE.get(key)
    if held is None or held[0] is not array:
        if len(_ON_DEVICE) > 64:
            _ON_DEVICE.clear()
        tensor = torch.from_numpy(np.ascontiguousarray(array, dtype=np.complex64))
        held = (array, tensor.to(device))
        _ON_DEVICE[key] = held
    return held[1]


_GRID_TRANSFORMS: dict[tuple, tuple] = {}


def _grid_transforms(
    matrix: np.ndarray | None, reverse: bool, columns: int, on_grid: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Return the linear maps of a readout onto image space along its grid and back to its samples, kept for as long as ``matrix`` is.

    ``into`` takes the samples onto the grid, runs it backwards where
    ``reverse``, and transforms it to image space (:func:`_to_hybrid`);
    ``out_of`` transforms back (:func:`_to_kspace`), undoes the reversal and
    returns to the samples through the pseudo-inverse of ``matrix``, or with
    ``on_grid`` stays on the grid.
    """
    key = (id(matrix), bool(reverse), columns, bool(on_grid))
    held = _GRID_TRANSFORMS.get(key)
    if held is None or held[0] is not matrix:
        if len(_GRID_TRANSFORMS) > 256:
            _GRID_TRANSFORMS.clear()
        identity = np.eye(columns, dtype=np.complex64)
        order = slice(None, None, -1) if reverse else slice(None)
        to_image = _to_hybrid(identity[order])
        to_kspace = _to_kspace(identity)[:, order]
        if matrix is not None:
            to_image = matrix.astype(np.complex64) @ to_image
            if not on_grid:
                to_kspace = to_kspace @ np.linalg.pinv(matrix).astype(np.complex64)
        held = (matrix, to_image.astype(np.complex64), to_kspace.astype(np.complex64))
        _GRID_TRANSFORMS[key] = held
    return held[1], held[2]


def geometric_basis_of(lines: np.ndarray, n_virtual: int) -> Basis:
    """Return the geometric basis of ``(coils, lines, readout)`` grid readouts: BART's per-position coil compression (``bart cc -G``).

    At each position of the readout in image space, the channels' covariance
    over the lines gives the ``n_virtual`` strongest virtual channels, so a
    channel that sees one side of the head is kept where that side lies, and
    neighbouring positions are aligned so each virtual channel's sensitivity
    stays smooth along the readout (Zhang et al., Magn Reson Med 2013,
    doi:10.1002/mrm.24267; :func:`bartorch.tools.cc` and
    :func:`bartorch.tools.ccapply`). The basis holds the projection
    ``bart ccapply -G`` applies at each position, ``(readout, n_virtual,
    coils)``, read off by applying it to one channel at a time.

    Raises
    ------
    ValueError
        If ``n_virtual`` exceeds the channels.
    """
    import torch
    from bartorch import tools

    coils, _, columns = lines.shape
    if n_virtual > coils:
        raise ValueError(f"cannot keep {n_virtual} virtual channels of {coils}")
    calibration = torch.from_numpy(
        np.ascontiguousarray(lines, dtype=np.complex64)
    ).reshape(coils, 1, lines.shape[1], columns)
    compression = tools.cc(
        calibration, channels=n_virtual, matrix=True, all_data=True, geometric=True
    )
    channels = np.zeros((coils, 1, coils, columns), dtype=np.complex64)
    channels[np.arange(coils), 0, np.arange(coils)] = 1.0
    applied = tools.ccapply(
        torch.from_numpy(_to_kspace(channels)),
        compression,
        channels=n_virtual,
        geometric=True,
    )
    matrix = np.ascontiguousarray(
        _to_hybrid(applied.cpu().numpy())[:, 0].transpose(2, 0, 1)
    ).astype(np.complex64)
    return Basis(matrix, n_virtual, digest(matrix, n_virtual, "geometric"))


def geometric_basis_on(basis: Basis, fov: float, columns: int, to_fov: float) -> Basis:
    """Return a geometric ``basis`` estimated on a readout grid over ``fov`` sampled at the ``columns`` positions of a grid over ``to_fov``.

    Both grids are centred as an FFT centres them (position ``n // 2`` at the
    centre). The projection at each new position is interpolated linearly
    between its neighbours, the outermost held beyond the basis's grid, and
    made orthonormal again by its polar factor (:func:`bartorch.tools.ccregrid`),
    so the virtual channels of a readout on the new grid are those of the
    basis where the two grids meet: a field pair sampled on another matrix
    than its scan is compressed onto the scan's channels.
    """
    import torch
    from bartorch import tools

    matrix = tools.ccregrid(
        torch.from_numpy(np.ascontiguousarray(basis.matrix, np.complex64)),
        fov,
        columns,
        to_fov,
    ).numpy()
    return Basis(
        matrix, basis.n_virtual, digest(matrix, basis.n_virtual, "geometric", basis.id)
    )


def _to_hybrid(line: np.ndarray) -> np.ndarray:
    """Return k-space along its last axis in image space (:func:`bartorch.fft`, centred, unitary)."""
    import bartorch
    import torch

    return bartorch.fft(
        torch.from_numpy(np.ascontiguousarray(line)), -1, inverse=True, unitary=True
    ).numpy()


def _to_kspace(line: np.ndarray) -> np.ndarray:
    """Return image space along its last axis in k-space (:func:`bartorch.fft`, centred, unitary)."""
    import bartorch
    import torch

    return bartorch.fft(
        torch.from_numpy(np.ascontiguousarray(line)), -1, unitary=True
    ).numpy()


def _compressed(buffer: ReconBuffer | None, basis: Basis) -> ReconBuffer | None:
    if buffer is None:
        return None
    compressed = copy.copy(buffer)
    compressed.kspace = _projected(
        np.ascontiguousarray(buffer.kspace, dtype=np.complex64), basis
    )
    compressed.coils = basis.n_virtual
    return compressed
