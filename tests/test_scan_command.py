"""The ``pulserver scan`` command: a design scanned on the virtual scanner, headless."""

import json
import shutil
import threading
from pathlib import Path

import bartorch.tools
import ismrmrd
import ismrmrd.hdf5
import numpy as np
import pypulseqpp as pp
import pytest
import torch
from _host import ANY_ORIENTATION, FIXTURE_LIMITS, FIXTURES, PLUGINS
from scipy.io import wavfile

from pulserver import _cli, virtual
from pulserver._zoo import ZOO_PAIRS
from pulserver.host import DesignStore
from pulserver.host._blocks import format_limits
from pulserver.host._store import find_scan
from pulserver.protocol._wire import PROTOCOL_BEGIN, PROTOCOL_END
from pulserver.proxy import ReconProxy
from pulserver.recon._runtime.readers import deserialize_config
from pulserver.virtual._command import (
    ORIENTATIONS,
    default_phantom,
    main,
    read_phantom,
)
from pulserver.virtual._stream import SAMPLE_RATE

RECON_PLUGINS = Path(__file__).parent / "recon_plugins"
DEADLINE = 180.0


def _limits(path, limits):
    path.write_text(format_limits(limits))
    return path


def _reply(capsys):
    """The design the command's reply names."""
    return capsys.readouterr().out.split()[1]


def test_a_headless_scan_records_the_series_the_virtual_scanner_acquires(
    tmp_path, capsys
):
    shutil.copytree(FIXTURES, tmp_path, dirs_exist_ok=True)
    store, mrd, sound = tmp_path / "designs", tmp_path / "raw.h5", tmp_path / "scan.wav"
    status = main(
        [
            "--seq",
            str(tmp_path / "gre_2d_3sl.seq"),
            "--limits",
            str(_limits(tmp_path / "limits.txt", FIXTURE_LIMITS)),
            "--store",
            str(store),
            "--orientation",
            "coronal",
            "--center",
            "10",
            "-5",
            "3",
            "--mrd",
            str(mrd),
            "--sound",
            str(sound),
            "--spacing",
            "2",
        ]
    )
    assert status == 0
    design = _reply(capsys)
    sequence = (
        DesignStore(store, find_scan(store, design)).directory(design) / "sequence.seq"
    )
    rotation = ORIENTATIONS["coronal"]
    tissue = default_phantom(4)
    field_t = FIXTURE_LIMITS["B0"]
    expected = virtual.simulate(
        sequence, tissue.tissue(2e-3, field_t=field_t), rotation=rotation
    )
    dataset = ismrmrd.hdf5.Dataset(str(mrd), "dataset", create_if_needed=False)
    try:
        acquisitions = [
            dataset.read_acquisition(i) for i in range(dataset.number_of_acquisitions())
        ]
    finally:
        dataset.close()
    assert len(acquisitions) == len(expected)
    for index, (acquisition, readout) in enumerate(
        zip(acquisitions, expected, strict=True)
    ):
        np.testing.assert_allclose(
            acquisition.data, readout, atol=1e-5 * np.abs(readout).max()
        )
        np.testing.assert_allclose(acquisition.position, (10.0, -5.0, 3.0))
        np.testing.assert_allclose(acquisition.slice_dir, rotation[:, 2])
        assert acquisition.scan_counter == index + 1
        assert acquisition.is_flag_set(ismrmrd.ACQ_LAST_IN_MEASUREMENT) == (
            index == len(expected) - 1
        )
    rate, audio = wavfile.read(sound)
    designed = pp.Sequence()
    designed.read(str(sequence))
    assert rate == SAMPLE_RATE
    assert audio.shape == (designed.sound().shape[1], 2)
    assert audio.dtype == np.int16


@pytest.fixture
def proxy(tmp_path):
    running = ReconProxy(tmp_path / "designs", RECON_PLUGINS, slots=1)
    running.bind(0)
    thread = threading.Thread(target=running.serve, daemon=True)
    thread.start()
    yield running
    running.close()
    thread.join(timeout=DEADLINE)


def test_a_headless_scan_streams_a_generated_design_to_a_proxy_and_keeps_its_image(
    proxy, tmp_path, capsys
):
    protocol = tmp_path / "protocol.txt"
    protocol.write_text(f"{PROTOCOL_BEGIN}\nTE: 5000\nnx: 32\nny: 32\n{PROTOCOL_END}\n")
    status = _cli.main(
        [
            "scan",
            "--plugins",
            str(PLUGINS),
            "--plugin",
            "gre2d",
            "--protocol",
            str(protocol),
            "--limits",
            str(_limits(tmp_path / "limits.txt", ANY_ORIENTATION)),
            "--store",
            str(tmp_path / "designs"),
            "--orientation",
            "sagittal",
            "--center",
            "0",
            "12",
            "-8",
            "--spacing",
            "2",
            "--recon",
            f"127.0.0.1:{proxy.port}",
            "--reconstruction",
            "gre2d",
            "--output",
            str(tmp_path / "images"),
        ]
    )
    assert status == 0
    assert capsys.readouterr().out.startswith("GENERATED ")
    dataset = ismrmrd.hdf5.Dataset(
        str(tmp_path / "images" / "images.h5"), "dataset", create_if_needed=False
    )
    try:
        image = dataset.read_image("images", 0)
    finally:
        dataset.close()
    assert np.abs(image.data).max() > 0.0
    rotation = ORIENTATIONS["sagittal"]
    # Voxel n // 2 of the centred grid lies half a voxel past the prescribed
    # centre along the read and phase axes.
    fov = pp.Sequence()
    fov.read(str(next((tmp_path / "designs").rglob("sequence.seq"))))
    half_voxel_mm = 1e3 * np.array([*fov.definitions["FOV"][:2], 0.0]) / (2 * 32)
    half_voxel_mm[2] = 0.0
    np.testing.assert_allclose(
        image.position, np.add((0.0, 12.0, -8.0), rotation @ half_voxel_mm), atol=1e-4
    )
    for direction, axis in zip(
        (image.read_dir, image.phase_dir, image.slice_dir), rotation.T, strict=True
    ):
        np.testing.assert_allclose(direction, axis, atol=1e-6)


def test_a_headless_scan_without_a_reconstruction_uses_the_shipped_pair_of_its_plugin(
    tmp_path, monkeypatch
):
    protocol = tmp_path / "protocol.txt"
    protocol.write_text(f"{PROTOCOL_BEGIN}\nTE: 5000\nnx: 32\nny: 32\n{PROTOCOL_END}\n")
    named = []
    monkeypatch.setattr(
        virtual,
        "send_series",
        lambda address, scan, design, readouts, config=None, **series: (
            named.append(config) or []
        ),
    )

    status = _cli.main(
        [
            "scan",
            "--plugins",
            str(PLUGINS),
            "--plugin",
            "gre2d",
            "--protocol",
            str(protocol),
            "--limits",
            str(_limits(tmp_path / "limits.txt", ANY_ORIENTATION)),
            "--store",
            str(tmp_path / "designs"),
            "--spacing",
            "2",
            "--recon",
            "127.0.0.1:9",
            "--output",
            str(tmp_path / "images"),
        ]
    )

    assert status == 0
    assert [deserialize_config(config) for config in named] == [
        {"parameters": {"config": ZOO_PAIRS["gre2d"]}}
    ]


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (["--recon", "127.0.0.1:9"], "must name its reconstruction"),
        (["--reconstruction", "pics_noncart"], "--reconstruction needs --recon"),
    ],
)
def test_a_scan_that_does_not_say_how_it_is_reconstructed_is_refused_before_it_starts(
    options, reason, capsys
):
    with pytest.raises(SystemExit) as refused:
        main(["--seq", "x.seq", "--limits", "limits.txt", *options])

    assert refused.value.code == 2
    assert reason in capsys.readouterr().err


def test_a_design_the_calls_refuse_ends_the_scan_with_their_error(tmp_path, capsys):
    shutil.copytree(FIXTURES, tmp_path, dirs_exist_ok=True)
    weak = {**FIXTURE_LIMITS, "max_grad": 1.0}
    status = main(
        [
            "--seq",
            str(tmp_path / "gre_2d_3sl.seq"),
            "--limits",
            str(_limits(tmp_path / "limits.txt", weak)),
            "--mrd",
            str(tmp_path / "raw.h5"),
        ]
    )
    assert status == 1
    assert capsys.readouterr().out.startswith("ERROR ")
    assert not (tmp_path / "raw.h5").exists()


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


def test_a_phantom_file_lists_the_fields_of_its_ellipses(tmp_path):
    path = tmp_path / "phantom.json"
    path.write_text(
        json.dumps(
            {
                "ellipses": [
                    {"centre": [0.01, 0.0, 0.0], "semi_axes": [0.05, 0.04], "t2": 0.07},
                    {
                        "centre": [0.0, 0.02, 0.0],
                        "semi_axes": [0.01, 0.01],
                        "shift_ppm": -3.45,
                    },
                ]
            }
        )
    )
    tissue = read_phantom(path, coils=3)
    assert tissue.coils == 3
    assert tissue.ellipses == (
        virtual.Ellipse((0.01, 0.0, 0.0), (0.05, 0.04), t2=0.07),
        virtual.Ellipse((0.0, 0.02, 0.0), (0.01, 0.01), shift_ppm=-3.45),
    )
    path.write_text(json.dumps({"vials": []}))
    with pytest.raises(ValueError, match="ellipses"):
        read_phantom(path)


def test_the_command_without_a_known_subcommand_prints_its_usage(capsys):
    assert _cli.main(["simulate"]) == 2
    assert "pulserver scan" in capsys.readouterr().err


def test_the_swap_turned_off_exchanges_the_readout_and_phase_axes_of_the_prescription():
    from pulserver.virtual._command import _parser, prescription

    on = _parser().parse_args(["--seq", "x.seq", "--limits", "l.txt"])
    off = _parser().parse_args(
        ["--seq", "x.seq", "--limits", "l.txt", "--no-swap-phase-freq"]
    )
    np.testing.assert_array_equal(prescription(on)[0], ORIENTATIONS["axial"])
    rotation = prescription(off)[0]
    np.testing.assert_array_equal(rotation[:, 0], ORIENTATIONS["axial"][:, 1])
    np.testing.assert_array_equal(rotation[:, 1], ORIENTATIONS["axial"][:, 0])
    np.testing.assert_array_equal(
        rotation[:, 2], np.cross(rotation[:, 0], rotation[:, 1])
    )


def _swapped_scan(proxy, tmp_path, swap):
    folder = tmp_path / ("on" if swap else "off")
    folder.mkdir()
    protocol = folder / "protocol.txt"
    protocol.write_text(f"{PROTOCOL_BEGIN}\nTE: 5000\nnx: 32\nny: 32\n{PROTOCOL_END}\n")
    status = _cli.main(
        [
            "scan",
            "--plugins",
            str(PLUGINS),
            "--plugin",
            "gre2d",
            "--protocol",
            str(protocol),
            "--limits",
            str(_limits(folder / "limits.txt", ANY_ORIENTATION)),
            "--store",
            str(tmp_path / "designs"),
            "--swap-phase-freq" if swap else "--no-swap-phase-freq",
            "--spacing",
            "2",
            "--recon",
            f"127.0.0.1:{proxy.port}",
            "--reconstruction",
            "gre2d",
            "--output",
            str(folder / "images"),
        ]
    )
    assert status == 0
    dataset = ismrmrd.hdf5.Dataset(
        str(folder / "images" / "images.h5"), "dataset", create_if_needed=False
    )
    try:
        return dataset.read_image("images", 0)
    finally:
        dataset.close()


def test_the_swap_turned_off_images_the_same_plane_with_readout_and_phase_exchanged(
    proxy, tmp_path, capsys
):
    on = _swapped_scan(proxy, tmp_path, True)
    off = _swapped_scan(proxy, tmp_path, False)
    np.testing.assert_allclose(off.read_dir, on.phase_dir, atol=1e-6)
    np.testing.assert_allclose(off.phase_dir, on.read_dir, atol=1e-6)
    # Indexed (phase, read), the image read along y is the transpose of the one
    # read along x, up to the half-voxel shift of the centred grids.
    reference = torch.from_numpy(np.abs(np.squeeze(on.data)).copy())
    exchanged = torch.from_numpy(np.abs(np.squeeze(off.data)).T.copy())
    assert bartorch.tools.nrmse(reference, exchanged) < 0.15


def test_legacy_reconstruction_output_helper_is_the_shared_writer():
    """The interpreter acceptance script can use its existing import until migration."""
    from pulserver.recon import write_reconstruction_outputs
    from pulserver.virtual._command import _received

    assert _received is write_reconstruction_outputs
