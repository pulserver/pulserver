"""Run every docstring example in the installed package.

Modules are collected by importing the package, not with ``--doctest-modules``
over ``src/``, which collides with a non-editable install.
"""

import doctest
import importlib
import inspect
import pkgutil
import re

import pytest

import pulserver as package


def _modules():
    yield package
    for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
        yield importlib.import_module(info.name)


@pytest.mark.parametrize("module", list(_modules()), ids=lambda module: module.__name__)
def test_every_docstring_example_runs(module, capsys):
    results = doctest.testmod(
        module, verbose=False, report=False, optionflags=doctest.ELLIPSIS
    )
    captured = capsys.readouterr()
    assert results.failed == 0, captured.out


SUBPACKAGES = (
    "design",
    "protocol",
    "tools",
    "recon",
    "mrd",
    "ir",
    "virtual",
    "host",
    "proxy",
    "validate",
)


def _sections(obj):
    doc = inspect.getdoc(obj) or ""
    return set(re.findall(r"^(\w+)\n-{3,}$", doc, flags=re.MULTILINE))


def _public_callables():
    for name in SUBPACKAGES:
        module = importlib.import_module(f"pulserver.{name}")
        for public in module.__all__:
            obj = getattr(module, public)
            if inspect.isclass(obj) or inspect.isfunction(obj):
                yield f"pulserver.{name}.{public}", obj


def _missing_sections(obj):
    sections = _sections(obj)
    missing = {"Examples"} - sections
    if inspect.isfunction(obj):
        signature = inspect.signature(obj)
        if any(p not in ("self", "cls") for p in signature.parameters):
            missing |= {"Parameters"} - sections
        returns = signature.return_annotation not in (
            None,
            "None",
            inspect.Signature.empty,
        )
        if returns and not sections & {"Returns", "Yields"}:
            missing.add("Returns")
    return missing


@pytest.mark.parametrize(
    ("name", "obj"),
    list(_public_callables()),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_every_public_function_and_class_documents_its_parameters_returns_and_an_example(
    name, obj
):
    assert _missing_sections(obj) == set(), name
