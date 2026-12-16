"""Three-plane localizer images drawn from a phantom's ground truth."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import ismrmrd
import numpy as np
import pydicom
import pypulseqpp as pp

from ..recon._runtime.mrd2dicom import MrdDicomBuilder

#: Read and phase directions of each plane along the physical axes, which are
#: the patient's LPS axes for a subject lying head first and supine: the
#: radiological views, anterior and superior at the top of the image.
PLANES = {
    "axial": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "coronal": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    "sagittal": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
}


def localizer(
    phantom: Any,
    *,
    field_t: float,
    subject: str = "",
    fov: float = 0.256,
    matrix: int = 128,
    thickness: float = 5e-3,
    centre: Sequence[float] = (0.0, 0.0, 0.0),
) -> list[pydicom.Dataset]:
    """Return the axial, coronal and sagittal images of a phantom's proton density, as DICOM.

    Each image is the phantom's proton density in a slab ``thickness`` thick
    through ``centre``, sampled at the centres of ``matrix`` by ``matrix`` pixels
    over ``fov`` with pixel ``matrix // 2`` on ``centre``, where a reconstruction's
    FFT puts it, as the phantom's ``proton_density`` gives it: the ground truth,
    with no sequence played. The images carry the geometry of the reconstructed
    ones, so a console plans on them as it plans on a scanned localizer.

    Parameters
    ----------
    phantom : Phantom or BrainWeb
        A :class:`~pulserver.virtual.Phantom` or :class:`~pulserver.virtual.BrainWeb`.
    field_t : float
        The magnet's field, in T, recorded as the imaging frequency.
    subject : str, default=''
        Patient name of the series.
    fov : float, default=0.256
        Field of view of each image, in metres.
    matrix : int, default=128
        Pixels along each side.
    thickness : float, default=0.005
        Slab thickness, in metres.
    centre : Sequence[float], default=(0.0, 0.0, 0.0)
        Physical point the three planes cross at, in metres.

    Returns
    -------
    list of pydicom.Dataset
        The axial, coronal and sagittal images, in that order.

    Notes
    -----
    - The read and phase directions along the physical axes, which are the
      patient's LPS axes for a subject lying head first and supine, are (1, 0, 0)
      and (0, 1, 0) for the axial plane, (1, 0, 0) and (0, 0, -1) for the coronal
      one, and (0, 1, 0) and (0, 0, -1) for the sagittal one: the radiological
      views.

    Examples
    --------
    >>> from pulserver.virtual import Ellipse, Phantom, localizer
    >>> head = Phantom([Ellipse((0.0, 0.0, 0.0), (0.08, 0.06))])
    >>> images = localizer(head, field_t=3.0, matrix=16)
    >>> len(images), images[0].Rows, images[0].Columns
    (3, 16, 16)
    """
    header = ismrmrd.xsd.ismrmrdHeader(
        experimentalConditions=ismrmrd.xsd.experimentalConditionsType(
            H1resonanceFrequency_Hz=round(pp.Opts().gamma * field_t)
        ),
        subjectInformation=ismrmrd.xsd.subjectInformationType(patientName=subject),
        measurementInformation=ismrmrd.xsd.measurementInformationType(
            patientPosition=ismrmrd.xsd.patientPositionType.HFS,
            seriesDescription="Localizer",
        ),
    )
    convert = MrdDicomBuilder(header)
    centre = np.asarray(centre, dtype=float)
    offsets = (np.arange(matrix) - matrix // 2) * fov / matrix
    rows, columns = np.meshgrid(offsets, offsets, indexing="ij")
    images = []
    for index, (read, phase) in enumerate(PLANES.values()):
        read, phase = np.asarray(read), np.asarray(phase)
        normal = np.cross(read, phase)
        points = centre + columns[..., None] * read + rows[..., None] * phase
        density = phantom.proton_density(
            points.reshape(-1, 3), normal=normal, thickness=thickness
        )
        image = ismrmrd.Image.from_array(
            density.reshape(matrix, matrix).astype(np.float32), transpose=False
        )
        head = image.getHead()
        head.position = tuple(1e3 * centre)
        head.read_dir = tuple(read)
        head.phase_dir = tuple(phase)
        head.slice_dir = tuple(normal)
        head.field_of_view = (1e3 * fov, 1e3 * fov, 1e3 * thickness)
        head.slice = index
        image.setHead(head)
        images.append(convert(image).dset)
    return images
