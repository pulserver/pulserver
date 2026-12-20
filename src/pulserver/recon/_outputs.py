"""Write reconstruction outputs from a replay or an acquisition stream."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def write_reconstruction_outputs(items: Sequence[Any], output: Path) -> int:
    """Write the reconstruction's images and texts; return the exit status.

    Images go to ``images.h5`` in ``output``, DICOM datasets to the files they
    are named by, and texts to standard output. The status is 1 when a text
    reports a refused or failed series.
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
