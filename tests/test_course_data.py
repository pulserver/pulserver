"""Recorded course data remain self-contained and versioned for notebooks."""

import ast
import importlib.util
import shutil
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "lesson,relative",
    [
        ("01_protocol_to_image", "image.dcm"),
        ("06_reconstruction_plugin", "series_ry1.h5"),
        ("07_recon_plugin", "series_ry2.h5"),
        ("08_receive", "series.h5"),
    ],
)
def test_recorded_course_fixture_is_available(lesson, relative, tmp_path):
    module = _module(DOCS / "course_data.py", "course_data")
    folder, _ = module.recorded_course(lesson, tmp_path)
    assert (folder / relative).is_file()


def test_a_downloaded_archive_is_checked_before_extracting(tmp_path):
    shutil.copyfile(DOCS / "course_data.py", tmp_path / "course_data.py")
    archive = tmp_path / "course-data.zip"
    shutil.copyfile(DOCS / "_static/course-data.zip", archive)
    module = _module(tmp_path / "course_data.py", "course_data")
    folder, _ = module.recorded_course("01_protocol_to_image", tmp_path / "valid")
    assert (folder / "localizer.dcm").is_file()
    with archive.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="does not match"):
        module.recorded_course("01_protocol_to_image", tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("release", ["latest", "v0.4.83"])
def test_colab_notebook_fetches_recorded_data_only_when_needed(release):
    module = _module(DOCS / "colab.py", "colab")

    def source(recorded):
        return "".join(
            module.setup_cells("01-course", release, recorded=recorded)[1]["source"]
        )

    assert "course_data.py" in source(True)
    assert f"/{release}/_static/course-data.zip" in source(True)
    assert "course-data.zip" not in source(False)
    assert "pulserver-virtual-scanner" not in source(True)


@pytest.mark.parametrize(
    "lesson",
    [
        "01_protocol_to_image",
        "03_evaluate",
        "05_fse_evaluate",
        "06_reconstruction_plugin",
        "07_recon_plugin",
        "08_receive",
    ],
)
def test_core_course_lessons_do_not_import_scanner(lesson):
    path = DOCS.parent / "gallery" / "01-course" / f"{lesson}.py"
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module or ""]
            modules.extend(f"{node.module}.{alias.name}" for alias in node.names)
        else:
            continue
        for module in modules:
            assert not (
                module in ("pulserver.virtual", "pulserver_virtual_scanner")
                or module.startswith(
                    ("pulserver.virtual.", "pulserver_virtual_scanner.")
                )
            ), f"{lesson} imports {module}"
