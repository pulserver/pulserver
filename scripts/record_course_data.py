"""Build the recorded-course archive from the immutable historic lessons.

Use a separate Linux CPU environment with exact releases:
  pip install pulserver-virtual-scanner==0.0.2 pulserver==0.4.82 \
      blochsim==0.0.37 bartorch==0.0.63 pypulseqpp==0.0.110 matplotlib
Run with CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 and
pass the unpacked v0.4.82 source tree (or checkout at ac4ca652...) and a new
output ZIP. This script checks the exact source SHA-256 before executing the
historic acquisition prefixes using the independent scanner. Artifacts have
volatile design IDs/timestamps; raw numerical reproducibility is tested
separately, rather than expecting the ZIP bytes to be deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

EXPECTED = {
    "pulserver-virtual-scanner": "0.0.2",
    "pulserver": "0.4.82",
    "blochsim": "0.0.37",
    "bartorch": "0.0.63",
    "pypulseqpp": "0.0.110",
}
SOURCE = {
    "01_protocol_to_image": (
        "d8a727848297c001293bf24487c44b84eadb69d6968af258c6e2e57b2f5d1e48",
        "# sphinx_gallery_start_ignore\nfrom figure_style",
    ),
    "06_reconstruction_plugin": (
        "d09aa6430cabfae124b2be244a16ba218b9237d5230551109d8ea38938571d06",
        "# %%\n# Raw data",
    ),
    "07_recon_plugin": (
        "32357eeaf7de4bde8bc1f251f4e1a04b906442e50223fe79c34b49f8339081bf",
        "# %%\n# FFT recon",
    ),
    "08_receive": (
        "f2c74257f34d6e31f6f4a1a99a477616efdf7e42ffb03985aed57e47d1ff1c1c",
        "# %%\n# Simulated series",
    ),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(course: Path, destination: Path) -> None:
    import ismrmrd
    import numpy as np
    import torch

    versions = {
        name: importlib.metadata.version(name)
        for name in (*EXPECTED, "torch", "numpy", "ismrmrd", "pydicom")
    }
    if {name: versions[name] for name in EXPECTED} != EXPECTED:
        raise RuntimeError(f"Run in the exact acquisition environment: {versions}")
    if torch.cuda.is_available():
        raise RuntimeError("Hide CUDA devices for this CPU reference acquisition")
    for name, (expected, marker) in SOURCE.items():
        if digest(course / f"{name}.py") != expected:
            raise RuntimeError(f"Historic course source differs: {name}")
        if marker not in (course / f"{name}.py").read_text():
            raise RuntimeError(f"Missing acquisition prefix delimiter: {name}")

    records = {}
    for name, (expected, marker) in SOURCE.items():
        path = course / f"{name}.py"
        prefix = (
            path.read_text()
            .split(marker, 1)[0]
            .replace(
                "from pulserver import virtual",
                "import pulserver_virtual_scanner as virtual",
            )
        )
        state = {}
        # Only the exact immutable historic source verified above is executed.
        exec(compile(prefix, str(path), "exec"), state)  # noqa: S102
        folder = destination / name
        folder.mkdir()
        if name == "01_protocol_to_image":
            if (
                state["status"] != 0
                or len(state["images"]) != 1
                or len(state["localizer"]) != 3
            ):
                raise RuntimeError("Incomplete first-scan results")
            image = state["images"][0]
            if image.pixel_array.shape != (64, 64):
                raise RuntimeError("Unexpected first-scan matrix")
            state["localizer"][0].save_as(
                folder / "localizer.dcm", enforce_file_format=True
            )
            image.save_as(folder / "image.dcm", enforce_file_format=True)
            records[name] = {
                "protocol": state["request"],
                "limits": state["system"],
                "design": state["design"],
            }
        else:
            store = state["store"]
            work = state.get("work", store)
            shutil.copytree(work, folder, dirs_exist_ok=True)
            records[name] = {"store": str(store.relative_to(work))}
        records[name]["source_sha256"] = expected
        print(name, "recorded", flush=True)

    # Lessons 6 and 7 share a fully sampled four-coil acquisition. Keep one
    # rather than two copies only after verifying all samples and design files.
    a = destination / "06_reconstruction_plugin"
    b = destination / "07_recon_plugin"
    with_a = ismrmrd.Dataset(str(a / "series.h5"), "dataset", create_if_needed=False)
    with_b = ismrmrd.Dataset(
        str(b / "series_ry1.h5"), "dataset", create_if_needed=False
    )
    try:
        count = with_a.number_of_acquisitions()
        if count != with_b.number_of_acquisitions():
            raise RuntimeError("The fully sampled acquisitions differ in length")
        for i in range(count):
            np.testing.assert_array_equal(
                with_a.read_acquisition(i).data, with_b.read_acquisition(i).data
            )
    finally:
        with_a.close()
        with_b.close()
    (sequence,) = a.glob("*/*/sequence.seq")
    (shared,) = b.glob(f"*/{sequence.parent.name}/sequence.seq")
    if digest(shared) != digest(sequence):
        raise RuntimeError("Shared design sequence differs")
    records["06_reconstruction_plugin"].update(
        {
            "folder": "07_recon_plugin",
            "series": "series_ry1.h5",
            "sequence": str(shared.relative_to(b)),
            "raw_readouts_equal": count,
        }
    )
    shutil.rmtree(a)
    meta = {
        "origin": "Pulserver v0.4.82 course, acquired by pulserver-virtual-scanner 0.0.2 on Linux CPU",
        "versions": versions,
        "lessons": records,
        "files": {
            str(p.relative_to(destination)): digest(p)
            for p in sorted(destination.rglob("*"))
            if p.is_file()
        },
    }
    (destination / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Exact v0.4.82 Pulserver source tree")
    parser.add_argument("output", type=Path, help="New ZIP file")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        record(args.source.resolve() / "gallery/01-course", directory)
        with ZipFile(
            args.output, "x", compression=ZIP_DEFLATED, compresslevel=6
        ) as archive:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(directory))
    print("SHA-256", digest(args.output), args.output)


if __name__ == "__main__":
    main()
