"""Shared prescription and reconstruction output helpers do not need a simulator."""

import subprocess
import sys

import ismrmrd
import numpy as np
import pytest

from pulserver.protocol import ORIENTATIONS
from pulserver.recon import write_reconstruction_outputs


def test_reconstruction_outputs(tmp_path, capsys):
    values = np.arange(6, dtype=np.float32).reshape(2, 3)
    image = ismrmrd.Image.from_array(values)
    assert (
        write_reconstruction_outputs(
            [image, "scan complete", "pulserver: refused another series"], tmp_path
        )
        == 1
    )
    assert (
        capsys.readouterr().out == "scan complete\npulserver: refused another series\n"
    )
    dataset = ismrmrd.Dataset(str(tmp_path / "images.h5"), "dataset", False)
    try:
        np.testing.assert_array_equal(dataset.read_image("images", 0).data, image.data)
    finally:
        dataset.close()


def test_prescription_orientations():
    assert set(ORIENTATIONS) == {"axial", "coronal", "sagittal"}
    for rotation in ORIENTATIONS.values():
        np.testing.assert_array_equal(rotation.T @ rotation, np.eye(3))
        assert np.linalg.det(rotation) == 1


def test_replay_does_not_import_virtual_scanner(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "from pulserver.protocol import ORIENTATIONS; "
            "from pulserver.recon import write_reconstruction_outputs; "
            "from pulserver.recon import _replay; "
            "assert not any(n.startswith('pulserver.virtual') for n in sys.modules)",
        ],
        check=True,
        cwd=tmp_path,
    )


@pytest.mark.parametrize("name", sorted(ORIENTATIONS))
def test_an_orientation_is_a_rotation_that_reads_encodes_and_selects_along_its_axes(
    name,
):
    rotation = ORIENTATIONS[name]
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0)
    columns = {
        "axial": ("x", "y", "z"),
        "coronal": ("x", "z", "-y"),
        "sagittal": ("y", "z", "x"),
    }
    for column, axis in zip(rotation.T, columns[name], strict=True):
        expected = np.zeros(3)
        expected["xyz".index(axis[-1])] = -1.0 if axis.startswith("-") else 1.0
        np.testing.assert_array_equal(column, expected)
