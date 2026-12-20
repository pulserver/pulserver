"""Write reconstruction outputs from a replay or an acquisition stream."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def write_reconstruction_outputs(items: Sequence[Any], output: Path) -> int:
    """Write reconstruction outputs to disk and standard output.

    Parameters
    ----------
    items : iterable
        MRD images, named DICOM datasets and text messages.
    output : pathlib.Path
        Directory created if absent; MRD images are appended to ``images.h5``
        and DICOM datasets are written to their named files.

    Returns
    -------
    int
        1 if any text message starts with ``pulserver:``, otherwise 0.

    Examples
    --------
    >>> from pathlib import Path
    >>> from tempfile import TemporaryDirectory
    >>> from pulserver.recon import write_reconstruction_outputs
    >>> with TemporaryDirectory() as directory:
    ...     write_reconstruction_outputs(["pulserver: refused"], Path(directory))
    pulserver: refused
    1
    """
    import ismrmrd
    import ismrmrd.hdf5

    from ._runtime.mrd2dicom import DicomWithName

    output.mkdir(parents=True, exist_ok=True)
    status = 0
    with contextlib.ExitStack() as stack:
        images = None
        for item in items:
            if isinstance(item, ismrmrd.Image):
                if images is None:
                    images = ismrmrd.hdf5.Dataset(
                        str(output / "images.h5"), "dataset", create_if_needed=True
                    )
                    stack.callback(images.close)
                images.append_image("images", item)
            elif isinstance(item, DicomWithName) and item.dset is not None:
                item.dset.save_as(output / item.filename, enforce_file_format=True)
            elif isinstance(item, str):
                sys.stdout.write(item.rstrip("\n") + "\n")
                status = 1 if item.startswith("pulserver:") else status
    return status
