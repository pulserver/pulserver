"""Write one reference page per shipped plugin from its own declarations."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pulserver
from pulserver._zoo import ZOO_PAIRS
from pulserver.design import load_sequence_plugin
from pulserver.protocol import UserKey
from pulserver.protocol._keys import StrEnum, UserNameKey

ZOO = Path(pulserver.__file__).parent / "_zoo"
SEQUENCES = ZOO / "sequences"
RECONS = ZOO / "recon"
#: Where the pages go, relative to the documentation source.
OUT = Path("generated") / "plugins"


def _sequence_function(path: Path) -> str:
    """Return the dotted name of the pypulseqpp function the plugin's ``generate()`` designs with."""
    tree = ast.parse(path.read_text())
    imported = {
        alias.asname or alias.name: f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    generate = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "generate"
    )
    names = [node.id for node in ast.walk(generate) if isinstance(node, ast.Name)]
    return next(
        imported[name]
        for name in names
        if imported.get(name, "").startswith("pypulseqpp.")
    )


def _summary(path: Path) -> str:
    return ast.get_docstring(ast.parse(path.read_text())) or ""


#: The preset values a time entry's menu offers, by the name the console shows.
PRESETS = {-1: "Minimum", -2: "Minimum"}
#: An explicit saturation band's entries, listed once as band ``<n>``.
BAND = re.compile(r"exsat(\d+)_")


def _number(value, preset: bool = False) -> str:
    value = getattr(value, "value", value)
    if isinstance(value, float):
        return f"{value:.10g}"
    if preset and value in PRESETS:
        return PRESETS[value]
    return str(value)


def _range(parameter, declared) -> str:
    if isinstance(declared, StrEnum):
        return "fixed"
    bounded = parameter.range_max != float("inf")
    span = f"{_number(parameter.range_min)} to {_number(parameter.range_max)}"
    if not parameter.options:
        return span if bounded else ""
    timed = parameter.unit == "us"
    menu = ", ".join(_number(option, timed) for option in parameter.options)
    if parameter.kind.value in ("int", "float") and bounded and parameter.options != tuple(
        range(int(parameter.range_min), int(parameter.range_max) + 1)
    ):
        return f"{span}; menu {menu}"
    return menu


def _source(path: Path) -> list[str]:
    relative = Path("..", "..", "..", "..", "src", "pulserver", "_zoo", path.parent.name, path.name)
    return [
        "",
        ":::{admonition} Source",
        ":class: dropdown",
        "",
        f"```{{literalinclude}} {relative.as_posix()}",
        ":language: python",
        "```",
        ":::",
        "",
    ]


def sequence_page(path: Path) -> str:
    """Return the page of the scanner-sequence plugin at ``path``."""
    name = path.stem
    plugin = load_sequence_plugin(path)
    listing = plugin.listing()
    function = _sequence_function(path)
    recon = ZOO_PAIRS.get(name)
    lines = [
        f"# `{name}`",
        "",
        _summary(path),
        "",
        f"Sequence function: `{function}`.",
    ]
    if recon:
        lines.append(f"Paired reconstruction plugin: [`{recon}`](../recon/{recon}.md).")
    lines += [
        "",
        "## Protocol",
        "",
        "Console parameters exposed by this plugin and their default values.",
        "Selecting *Minimum* for TE or TR requests the shortest duration achievable",
        "by the sequence design.",
        "",
        "| Entry | Argument | Default | Range or choices | Unit |",
        "| --- | --- | --- | --- | --- |",
    ]
    bands = 0
    for key, parameter in listing.items():
        if isinstance(key, UserNameKey) or parameter.mode.value == "off":
            continue
        declared = plugin.protocol.get(key)
        argument = getattr(declared, "argument", None)
        entry = f"`{key.value}`"
        band = BAND.match(key.value)
        if band:
            bands = max(bands, int(band.group(1)))
            if band.group(1) != "1":
                continue
            entry = f"`{BAND.sub('exsat<n>_', key.value)}`"
            argument = BAND.sub("exsat<n>_", argument)
        if isinstance(key, UserKey):
            named = listing.get(UserNameKey[key.name])
            if named is not None:
                entry = f"`{key.value.removesuffix('_value')}`: {named.value}"
        lines.append(
            f"| {entry} | {f'`{argument}`' if argument else ''} "
            f"| {_number(parameter.value, parameter.unit == 'us')} | {_range(parameter, declared)} | {parameter.unit} |"
        )
    if bands:
        lines += ["", f"`exsat<n>_` entries are repeated for each of the {bands} saturation bands. The table shows the default values for band 1."]
    lines += _source(path)
    return "\n".join(lines) + "\n"


def recon_page(path: Path) -> str:
    """Return the page of the reconstruction plugin at ``path``."""
    name = path.stem
    paired = sorted(sequence for sequence, recon in ZOO_PAIRS.items() if recon == name)
    lines = [f"# `{name}`", "", _summary(path), ""]
    if paired:
        links = ", ".join(f"[`{sequence}`](../sequences/{sequence}.md)" for sequence in paired)
        lines.append(f"Paired with: {links}.")
    lines += _source(path)
    return "\n".join(lines) + "\n"


def write(srcdir: str | Path) -> int:
    """Write every page under ``generated/plugins`` and return how many changed."""
    changed = 0
    for folder, render in (("sequences", sequence_page), ("recon", recon_page)):
        source = SEQUENCES if folder == "sequences" else RECONS
        target = Path(srcdir) / OUT / folder
        target.mkdir(parents=True, exist_ok=True)
        for path in sorted(source.glob("[!_]*.py")):
            page = target / f"{path.stem}.md"
            text = render(path)
            if not page.exists() or page.read_text() != text:
                page.write_text(text)
                changed += 1
    return changed
