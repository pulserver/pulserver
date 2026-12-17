"""A map one series of an exam measures, with the geometry a later series resamples it from."""

from __future__ import annotations

__all__ = ["ExamImage"]

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._buffers import ReconData
from .plugin import ReconContext

#: The fields of an MRD ``ImageHeader`` that place an image in the scanner.
_GEOMETRY = (
    "position",
    "read_dir",
    "phase_dir",
    "slice_dir",
    "field_of_view",
    "matrix_size",
)


@dataclass(frozen=True, eq=False)
class ExamImage:
    """Calibration image with geometry for reuse across series in an exam.

    A calibration series can store a map and its acquisition geometry using
    ``context.b1_map = ExamImage.from_unit(b1, context, data)``. Subsequent reconstruction
    can resample it to a new unit with ``context.b1_map.resample_to_unit(context, data)``,
    and a design plugin can resample to a prescribed grid with :meth:`resample`. Reslicing
    uses the source and target geometries, without registration
    (:func:`bartorch.correct.reslice`).

    Attributes
    ----------
    data : ndarray
        ``(..., z, y, x)``: ``x`` the readout, ``y`` the phase encode, ``z``
        the partition or slice.
    header : str
        The MRD XML header of the series that measured it; empty offline.
    geometry : dict or tuple of dict
        MRD image geometry: one dictionary for a volume, or one per slice along ``z`` for
        a stack.

    Notes
    -----
    - ``geometry`` is given as the fields of an MRD ``ImageHeader``: ``position``
      (mm, the centre of voxel ``n // 2`` along each axis), ``read_dir``,
      ``phase_dir``, ``slice_dir``, ``field_of_view`` (mm; read, phase, slice) and
      ``matrix_size`` (read, phase, slice).

    Examples
    --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(encoding=[NS(encodedSpace=space, reconSpace=space)])
        >>> context = recon.ReconContext.offline(header)
        >>> acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 8), dtype=np.complex64))
        >>> acquisition.center_sample = 4
        >>> acquisition.idx.kspace_encode_step_1 = 2
        >>> acquisition.position[:] = (1.0, 2.0, 3.0)
        >>> acquisition.read_dir[:] = (1.0, 0.0, 0.0)
        >>> acquisition.phase_dir[:] = (0.0, 1.0, 0.0)
        >>> acquisition.slice_dir[:] = (0.0, 0.0, 1.0)
        >>> class Unit(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         self.unit = data
        >>> plugin = Unit()
        >>> plugin.startup(context)
        >>> _ = plugin.receive(acquisition, context)
        >>> _ = plugin.flush(context)
        >>> unit = plugin.unit
        >>> b1 = recon.ExamImage.from_unit(np.ones((4, 8)), context, unit)
        >>> context.b1_map = b1
        >>> context.b1_map.resample_to_unit(context, unit).shape
        (1, 4, 8)
    """

    data: np.ndarray
    header: str
    geometry: dict[str, tuple] | tuple[dict[str, tuple], ...]

    @classmethod
    def from_unit(cls, data: Any, context: ReconContext, unit: ReconData) -> ExamImage:
        """Construct an image with the reconstruction geometry of ``unit``.

        The input array has shape ``(..., [z,] y, x)`` on the unit's reconstruction grid.
        Its geometry corresponds to a :class:`~pulserver.recon.ReconResult` produced from
        that unit.

        Parameters
        ----------
        data : array_like
            Image on the unit's grid; a ``(y, x)`` array gains a leading ``z``
            axis of one. A torch tensor is moved to the host.
        context : ReconContext
            Scan context; its header is stored with the image.
        unit : ReconData
            The unit ``data`` was reconstructed from.

        Returns
        -------
        ExamImage
            ``data`` as a NumPy array with the unit's geometry.

        Raises
        ------
        ValueError
            If the unit holds no k-space.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(encoding=[NS(encodedSpace=space, reconSpace=space)])
        >>> context = recon.ReconContext.offline(header)
        >>> acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 8), dtype=np.complex64))
        >>> acquisition.center_sample = 4
        >>> acquisition.idx.kspace_encode_step_1 = 2
        >>> acquisition.position[:] = (1.0, 2.0, 3.0)
        >>> acquisition.read_dir[:] = (1.0, 0.0, 0.0)
        >>> acquisition.phase_dir[:] = (0.0, 1.0, 0.0)
        >>> acquisition.slice_dir[:] = (0.0, 0.0, 1.0)
        >>> class Unit(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         self.unit = data
        >>> plugin = Unit()
        >>> plugin.startup(context)
        >>> _ = plugin.receive(acquisition, context)
        >>> _ = plugin.flush(context)
        >>> unit = plugin.unit
        >>> image = recon.ExamImage.from_unit(np.ones((4, 8)), context, unit)
        >>> image.data.shape, image.geometry["matrix_size"]
        ((1, 4, 8), (8, 4, 1))
        """
        values = np.asarray(data.detach().cpu() if hasattr(data, "detach") else data)
        if values.ndim == 2:
            values = values[None]
        return cls(values, _xml(context.header), _unit_geometry(context, unit))

    def resample_to_unit(
        self, context: ReconContext, unit: ReconData, **kwargs: Any
    ) -> np.ndarray:
        """Return the image resampled onto the reconstruction grid of ``unit``.

        ``(..., z, y, x)`` with the unit's matrix, ``z`` one for a plane.
        Keyword arguments go to :func:`bartorch.correct.reslice`: ``interpolation``
        and ``fill``. bartorch is imported here, and SimpleITK by it.

        Parameters
        ----------
        context : ReconContext
            Scan context of the series that reads the image.
        unit : ReconData
            The unit whose reconstruction grid is the target.
        **kwargs
            Passed to :func:`bartorch.correct.reslice`.

        Returns
        -------
        ndarray
            The resampled image, ``(..., z, y, x)``.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(encoding=[NS(encodedSpace=space, reconSpace=space)])
        >>> context = recon.ReconContext.offline(header)
        >>> acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 8), dtype=np.complex64))
        >>> acquisition.center_sample = 4
        >>> acquisition.idx.kspace_encode_step_1 = 2
        >>> acquisition.position[:] = (1.0, 2.0, 3.0)
        >>> acquisition.read_dir[:] = (1.0, 0.0, 0.0)
        >>> acquisition.phase_dir[:] = (0.0, 1.0, 0.0)
        >>> acquisition.slice_dir[:] = (0.0, 0.0, 1.0)
        >>> class Unit(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         self.unit = data
        >>> plugin = Unit()
        >>> plugin.startup(context)
        >>> _ = plugin.receive(acquisition, context)
        >>> _ = plugin.flush(context)
        >>> unit = plugin.unit
        >>> image = recon.ExamImage.from_unit(np.ones((4, 8)), context, unit)
        >>> image.resample_to_unit(context, unit).shape
        (1, 4, 8)
        """
        return self.resample(_unit_geometry(context, unit), **kwargs)

    def resample(self, geometry: Any, **kwargs: Any) -> np.ndarray:
        """Return the image resampled onto the grid ``geometry`` describes.

        A design plugin can supply a prescribed target geometry without a reconstruction
        unit. ``geometry`` uses the fields of :attr:`geometry`, one dictionary per volume
        or plane. The result has shape ``(..., z, y, x)`` on that grid. Keyword arguments
        (e.g. ``interpolation`` and ``fill``) are passed to
        :func:`bartorch.correct.reslice`.

        Parameters
        ----------
        geometry : dict or tuple of dict
            Target grid, with the fields of :attr:`geometry`.
        **kwargs
            Passed to :func:`bartorch.correct.reslice`.

        Returns
        -------
        ndarray
            The resampled image, ``(..., z, y, x)``.

        Examples
        --------
        >>> import numpy as np
        >>> from types import SimpleNamespace as NS
        >>> import ismrmrd
        >>> import pulserver.recon as recon
        >>> xyz = lambda x, y, z: NS(x=x, y=y, z=z)
        >>> space = NS(matrixSize=xyz(8, 4, 1), fieldOfView_mm=xyz(200.0, 100.0, 5.0))
        >>> header = NS(encoding=[NS(encodedSpace=space, reconSpace=space)])
        >>> context = recon.ReconContext.offline(header)
        >>> acquisition = ismrmrd.Acquisition.from_array(np.ones((2, 8), dtype=np.complex64))
        >>> acquisition.center_sample = 4
        >>> acquisition.idx.kspace_encode_step_1 = 2
        >>> acquisition.position[:] = (1.0, 2.0, 3.0)
        >>> acquisition.read_dir[:] = (1.0, 0.0, 0.0)
        >>> acquisition.phase_dir[:] = (0.0, 1.0, 0.0)
        >>> acquisition.slice_dir[:] = (0.0, 0.0, 1.0)
        >>> class Unit(recon.ReconPlugin):
        ...     def recon(self, context, branch, data):
        ...         self.unit = data
        >>> plugin = Unit()
        >>> plugin.startup(context)
        >>> _ = plugin.receive(acquisition, context)
        >>> _ = plugin.flush(context)
        >>> unit = plugin.unit
        >>> image = recon.ExamImage.from_unit(np.ones((4, 8)), context, unit)
        >>> image.resample(image.geometry).shape
        (1, 4, 8)
        """
        from bartorch.correct import reslice

        return reslice(self.data, self.geometry, geometry, **kwargs)


def _xml(header: Any) -> str:
    """Return an MRD header serialized; empty for anything else, such as an offline header."""
    import ismrmrd

    if isinstance(header, ismrmrd.xsd.ismrmrdHeader):
        return ismrmrd.xsd.ToXML(header)
    return header if isinstance(header, str) else ""


def _unit_geometry(context: ReconContext, unit: ReconData) -> dict[str, tuple]:
    """Return the geometry of the image a unit reconstructs, as its images carry it."""
    buffer = unit.data if unit.data is not None else unit.ref
    if buffer is None:
        raise ValueError("the unit holds no k-space, so its geometry is not known")
    reference = buffer.reference
    encoding = context.header.encoding[buffer.space.index]
    region = getattr(encoding, "reconSpace", None) or encoding.encodedSpace
    fov, matrix = region.fieldOfView_mm, region.matrixSize
    geometry = {
        name: tuple(float(v) for v in getattr(reference, name))
        for name in _GEOMETRY[:4]
    }
    geometry["field_of_view"] = (float(fov.x), float(fov.y), float(fov.z))
    geometry["matrix_size"] = (int(matrix.x), int(matrix.y), int(matrix.z))
    return geometry
