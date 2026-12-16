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


#: Sections whose entries are each read at a glance.
_ENTRY_SECTIONS = ("Parameters", "Other Parameters", "Returns", "Yields", "Attributes")

#: The longest description of one entry, in lines.
_ENTRY_LINES = 2


def _public_members():
    """Every public callable, and every public method and property of a public class."""
    seen = set()
    for name, obj in _public_callables():
        members = [(name, obj)]
        if inspect.isclass(obj):
            for key, value in vars(obj).items():
                member = value.fget if isinstance(value, property) else value
                member = getattr(member, "__func__", member)
                if not key.startswith("_") and inspect.isfunction(member):
                    members.append((f"{name}.{key}", member))
        for member_name, member in members:
            if id(member) not in seen:
                seen.add(id(member))
                yield member_name, member


def _long_entries(obj):
    """``(section, entry, lines)`` of every entry described in more than ``_ENTRY_LINES`` lines."""
    lines = (inspect.getdoc(obj) or "").splitlines()
    found = []
    section = None
    entry = None
    count = 0
    for at, line in enumerate(lines):
        underline = at + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[at + 1])
        if underline:
            if entry is not None and count > _ENTRY_LINES:
                found.append((section, entry, count))
            section = line.strip()
            entry = None
            continue
        if section not in _ENTRY_SECTIONS or re.fullmatch(r"-{3,}", line):
            continue
        if line and not line.startswith(" "):
            if entry is not None and count > _ENTRY_LINES:
                found.append((section, entry, count))
            entry = line
            count = 0
        elif line.strip():
            count += 1
    if section in _ENTRY_SECTIONS and entry is not None and count > _ENTRY_LINES:
        found.append((section, entry, count))
    return found


@pytest.mark.parametrize(
    ("name", "obj"),
    list(_public_members()),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_every_parameter_and_return_of_the_public_api_is_described_in_two_lines(
    name, obj
):
    assert _long_entries(obj) == [], name


_SUMMARY_LINES = 8


def _summary_lines(obj):
    """Non-blank lines of the docstring before its first section header."""
    lines = (inspect.getdoc(obj) or "").splitlines()
    count = 0
    for at, line in enumerate(lines):
        if at + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[at + 1]):
            break
        count += bool(line.strip())
    return count


@pytest.mark.parametrize(
    ("name", "obj"),
    list(_public_members()),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_every_public_docstring_summarizes_in_eight_lines_and_names_no_private_object(
    name, obj
):
    assert _summary_lines(obj) <= _SUMMARY_LINES, name
    assert re.search(r"``_\w", inspect.getdoc(obj) or "") is None, name
