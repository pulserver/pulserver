"""The shipped plugins are written with pulserver's public API alone."""

import ast
from pathlib import Path

import pytest

import pulserver._zoo

ZOO = Path(pulserver._zoo.__file__).parent
MODULES = sorted(ZOO.rglob("*.py"))


def _private_imports(path):
    """Yield each import of ``path`` that names a private pulserver module or object outside ``pulserver._zoo``."""
    package = ["pulserver", "_zoo", *path.relative_to(ZOO).parent.parts]
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*base, *(node.module or "").split(".")]).strip(".")
            targets = [f"{module}.{alias.name}" for alias in node.names]
        else:
            continue
        for target in targets:
            parts = target.split(".")
            if parts[0] != "pulserver" or parts[1:2] == ["_zoo"]:
                continue
            if any(part.startswith("_") for part in parts[1:]):
                yield f"line {node.lineno}: {target}"


@pytest.mark.parametrize("path", MODULES, ids=lambda path: str(path.relative_to(ZOO)))
def test_a_shipped_plugin_imports_nothing_private_of_pulserver(path):
    assert list(_private_imports(path)) == []
