"""Every parameter a docstring documents is one the signature has, typed and at its default.

A Parameters entry reads ``name : type`` and names a parameter of the callable
it documents; a parameter with a default states it as ``default=value``, the
signature's. The sources are
parsed rather than imported, so the check needs no compiled extension.
"""

import ast
import math
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SOURCES = sorted(ROOT.joinpath("src/pulserver").rglob("*.py"))
HEADER = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)(?:\s*:\s*(.*))?$"
)
DEFAULT = re.compile(r"(?:^|,\s*)default\s*=\s*(.+)$")
SECTIONS = ("Parameters", "Other Parameters")


def _callables(tree):
    """``(documented node, function whose signature applies, docstring)``."""
    for node in ast.walk(tree):
        target = node
        if isinstance(node, ast.ClassDef):
            target = next(
                (
                    item
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__"
                ),
                None,
            )
        if not isinstance(target, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=True)
        if doc and any(
            f"{section}\n{'-' * len(section)}" in doc for section in SECTIONS
        ):
            yield node, target, doc


def _documented(doc):
    """Map each documented parameter name to the text after its colon."""
    lines = doc.splitlines()
    out = {}
    for section in SECTIONS:
        if section not in lines:
            continue
        start = lines.index(section) + 2
        for line in lines[start:]:
            if (
                line
                and not line.startswith(" ")
                and line.rstrip()
                in (
                    *SECTIONS,
                    "Returns",
                    "Yields",
                    "Raises",
                    "Warns",
                    "Notes",
                    "Examples",
                    "Attributes",
                    "See Also",
                    "References",
                )
            ):
                break
            if not line or line.startswith(" "):
                continue
            match = HEADER.match(line.strip())
            if match:
                for name in map(str.strip, match.group(1).split(",")):
                    out[name.lstrip("*")] = match.group(2) or ""
    return out


def _value(text):
    """A default as a value, so that ``0.0`` and ``0``, or ``np.inf`` and ``inf``, compare equal."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        try:
            return eval(text, {"np": np, "math": math, "inf": math.inf})  # noqa: S307
        except Exception:
            return text


def _expression(text):
    """A default as its syntax tree, so that two lambdas written alike compare equal."""
    try:
        return ast.dump(ast.parse(text, mode="eval"))
    except SyntaxError:
        return None


def _same_default(stated, expected):
    if _value(stated) == _value(expected):
        return True
    tree = _expression(stated)
    return tree is not None and tree == _expression(expected)


def _signature(node):
    positional = node.args.posonlyargs + node.args.args
    defaults = [None] * (len(positional) - len(node.args.defaults)) + list(
        node.args.defaults
    )
    out = {
        arg.arg: None if default is None else ast.unparse(default)
        for arg, default in zip(
            positional + node.args.kwonlyargs,
            defaults + list(node.args.kw_defaults),
            strict=True,
        )
    }
    variadic = {a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None}
    return out, variadic


CASES = [
    pytest.param(
        path, owner, function, doc, id=f"{path.relative_to(ROOT)}:{owner.lineno}"
    )
    for path in SOURCES
    for owner, function, doc in _callables(ast.parse(path.read_text()))
]


@pytest.mark.parametrize("path,owner,function,doc", CASES)
def test_documented_parameters_match_the_signature(path, owner, function, doc):
    defaults, variadic = _signature(function)
    errors = []
    for name, spec in _documented(doc).items():
        if name in variadic:
            continue
        if name not in defaults:
            errors.append(f"{name} is documented but is not a parameter")
            continue
        if not spec.strip():
            errors.append(f"{name} states no type")
        if "optional" in spec:
            errors.append(f"{name} says optional rather than default=value")
        match = DEFAULT.search(spec)
        if match is None:
            if defaults[name] is not None:
                errors.append(f"{name} omits default={defaults[name]}")
            continue
        stated, expected = match.group(1).strip(), defaults[name]
        if expected is None:
            errors.append(f"{name} is required but documents default={stated}")
        elif not _same_default(stated, expected):
            errors.append(
                f"{name} documents default={stated}; the signature has {expected}"
            )
    assert not errors, "; ".join(errors)


def test_a_documented_parameter_the_signature_lacks_is_found():
    source = '''
def f(x, *, step=0.5):
    """Do something.

    Parameters
    ----------
    x : float
        The input.
    steps : float, default=0.5
        Stale name.
    """
'''
    ((_, function, doc),) = _callables(ast.parse(source))
    defaults, _ = _signature(function)
    documented = _documented(doc)
    assert set(documented) - set(defaults) == {"steps"}


@pytest.mark.parametrize("spacing", ["lambda: False", "lambda : False"])
def test_a_lambda_default_matches_however_the_signature_renders_it(spacing):
    assert _same_default("lambda: False", spacing)
    assert not _same_default("lambda: True", spacing)
