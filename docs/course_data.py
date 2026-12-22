"""Load the pinned MRD/DICOM course data without installing a scanner."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

#: Check the archive before reading or extracting any of its entries.
SHA256 = "ce98db834517c23f8664c7137b075dbc10b46c25794cb89340ac2de0d289e9e6"


def recorded_course(lesson: str, destination: Path) -> tuple[Path, dict]:
    """Extract a lesson's immutable recorded data to a writable directory."""
    archive = Path(__file__).with_name("_static") / "course-data.zip"
    if not archive.is_file():
        archive = Path(__file__).with_name("course-data.zip")
    if not archive.is_file():
        raise FileNotFoundError(
            "Download course-data.zip next to course_data.py from the course page."
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
        raise ValueError(
            "The recorded course archive does not match this course version"
        )
    with ZipFile(archive) as source:
        provenance = json.loads(source.read("provenance.json"))
        metadata = provenance["lessons"][lesson]
        folder = metadata.get("folder", lesson)
        for name, digest in provenance["files"].items():
            if not name.startswith(folder + "/"):
                continue
            payload = source.read(name)
            if hashlib.sha256(payload).hexdigest() != digest:
                raise ValueError(f"Recorded course file hash does not match: {name}")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
    return destination / folder, metadata
