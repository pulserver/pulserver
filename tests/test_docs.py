"""Run the examples of the user guide and the course lessons, hold every public name to an API page, keep the sidebar in the family's order, explanations to their layout and the examples page to its course and Tours."""

import doctest
import importlib
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
GUIDE_PAGES = sorted((DOCS / "user-guide").glob("*.md"))
SUBPACKAGES = (
    "design",
    "host",
    "ir",
    "mrd",
    "protocol",
    "proxy",
    "recon",
    "tools",
    "validate",
    "virtual",
)
#: The top-level sections in the documentation's reading order.
SECTIONS = (
    "user-guide/index",
    "examples/index",
    "explanations/index",
    "api/index",
    "technical-reference/index",
    "developer-guide/index",
    "misc/index",
)


def _toctree(page):
    """The entries of the first toctree of a page, in order."""
    block = re.search(r"```\{toctree\}\n(.*?)```", page.read_text(), flags=re.S)
    return [
        line.strip()
        for line in block.group(1).splitlines()
        if line.strip() and not line.startswith(":")
    ]


def test_the_sidebar_lists_the_sections_in_order():
    assert tuple(_toctree(DOCS / "index.md")) == SECTIONS


@pytest.mark.parametrize("page", GUIDE_PAGES, ids=lambda page: page.name)
def test_every_user_guide_example_runs(page):
    # A closing code fence ends an example's expected output.
    text = re.sub(r"^```\s*$", "", page.read_text(encoding="utf-8"), flags=re.M)
    test = doctest.DocTestParser().get_doctest(text, {}, page.stem, str(page), 0)
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    runner.run(test)
    assert runner.summarize(verbose=False).failed == 0


LESSONS = sorted((DOCS.parent / "gallery" / "01-course").glob("[0-9]*.py"))


def _lesson_examples(lesson):
    """The ``pycon`` blocks of a lesson's text cells, as one doctest source."""
    lines = [
        line[2:] if line.startswith("# ") else line.lstrip("#")
        for line in lesson.read_text().splitlines()
        if line.startswith("#")
    ]
    blocks, current = [], None
    for line in lines:
        if line.strip() == ".. code-block:: pycon":
            current = []
            blocks.append(current)
        elif current is not None and (line.startswith("   ") or not line.strip()):
            current.append(line[3:])
        else:
            current = None
    return "\n".join("\n".join(block) for block in blocks)


def test_every_course_lesson_example_runs():
    """The ``pycon`` blocks of the lessons run in order, sharing one namespace."""
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    namespace = {}
    for lesson in LESSONS:
        source = _lesson_examples(lesson)
        test = doctest.DocTestParser().get_doctest(
            source, namespace, lesson.name, str(lesson), 0
        )
        runner.run(test, clear_globs=False)
        namespace.update(test.globs)
    assert runner.summarize(verbose=False).failed == 0


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_every_public_name_is_listed_on_an_api_page(name):
    module = importlib.import_module(f"pulserver.{name}")
    # An object an interpreter calls is listed on a Service internals page.
    page = "\n".join(p.read_text() for p in (DOCS / "api").glob("*.md"))
    listed = set(
        re.findall(rf"^\| {{obj}}`~pulserver\.{name}\.(\w+)`", page, flags=re.MULTILINE)
    )
    assert set(module.__all__) - listed == set()


GALLERY = DOCS.parent / "gallery"
SCRIPTS = sorted(GALLERY.glob("*/[0-9]*.py"))


@pytest.mark.parametrize(
    "script", SCRIPTS, ids=lambda script: f"{script.parent.name}/{script.name}"
)
def test_every_gallery_script_is_listed_on_a_landing_page(script):
    page = f"/generated/gallery/{script.parent.name}/{script.stem}"
    landing = "\n".join(p.read_text() for p in (DOCS / "examples").glob("*.md"))
    assert f"{{doc}}`{page}`" in landing
    assert f"\n{page}\n" in landing


def test_every_gallery_section_is_built():
    conf = (DOCS / "conf.py").read_text()
    for section in sorted(p for p in GALLERY.iterdir() if p.is_dir()):
        assert f'"../gallery/{section.name}"' in conf


EXPLANATIONS = sorted(
    p for p in (DOCS / "explanations").glob("*.md") if p.name != "index.md"
)
COVERAGE = DOCS / "developer-guide" / "test-coverage.md"
TLDR = "```{admonition} TL;DR\n:class: tldr\n"


@pytest.mark.parametrize("page", EXPLANATIONS, ids=lambda page: page.stem)
def test_an_explanation_opens_with_a_tldr_and_has_no_capabilities_or_second_person(
    page,
):
    text = page.read_text()
    title, rest = text.split("\n", 1)
    assert title.startswith("# ")
    assert rest.lstrip("\n").startswith(TLDR)
    assert text.count("TL;DR") == 1
    assert "\n## Capabilities" not in text
    assert not re.search(r"\byou(r|rs)?\b", text, flags=re.I), "uses the second person"


@pytest.mark.parametrize("page", EXPLANATIONS, ids=lambda page: page.stem)
def test_an_explanation_links_to_related_documentation(page):
    text = page.read_text()
    assert re.search(r"\{(?:doc|ref)\}`", text)
    assert text.count("```{note}") <= 1
    assert text.count("```{tip}") <= 1


GALLERY_SCRIPTS = sorted(GALLERY.glob("*/[0-9]*.py"))


@pytest.mark.parametrize("script", GALLERY_SCRIPTS, ids=lambda script: script.stem)
def test_a_gallery_script_states_its_learning_objectives_in_its_opening(script):
    opening = script.read_text().split('"""', 2)[1]
    assert "**Learning objectives**\n\n- " in opening


def test_no_landing_page_carries_a_tldr():
    for page in DOCS.rglob("index.md"):
        if "generated" not in page.parts and "build" not in page.parts:
            assert "TL;DR" not in page.read_text(), page


def _section(text, heading):
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize(
    ("heading", "directory"), [("Course", "01-course"), ("Tours", "02-tours")]
)
def test_the_examples_page_lists_the_course_then_the_tours_in_order(heading, directory):
    text = (DOCS / "examples" / "index.md").read_text()
    assert text.index("\n## Course\n") < text.index("\n## Tours\n")
    table = _section(text, heading)
    pages = [
        f"/generated/gallery/{directory}/{script.stem}"
        for script in sorted((GALLERY / directory).glob("[0-9]*.py"))
    ]
    assert pages
    positions = [table.index(f"{{doc}}`{page}`") for page in pages]
    assert positions == sorted(positions)


TESTS = Path(__file__).resolve().parent
_CITED_TEST = re.compile(
    r"\*(?P<name>[^*`]+)\*|\((?P<files>`[\w/]+\.py`(?:, `[\w/]+\.py`)*)\)"
)


def _cited_tests(page):
    """Pairs of (test name, test files) from the Tests of a page's capabilities.

    A name takes the files of the parenthesis that follows it; a name with
    none is looked up in every test file.
    """
    pairs = []
    for line in page.read_text().splitlines():
        tests = re.search(r"\bTests?: (.*)", line)
        if not tests:
            continue
        waiting = []
        for token in _CITED_TEST.finditer(tests.group(1)):
            if token["name"]:
                waiting.append(token["name"])
                continue
            files = re.findall(r"`([\w/]+\.py)`", token["files"])
            pairs += [(name, files) for name in waiting]
            waiting = []
        pairs += [(name, []) for name in waiting]
    return pairs


def _squash(text):
    """The letters and digits of a title or test name, lower case."""
    return re.sub(r"[\W_]+", "", text.lower())


@pytest.mark.parametrize("page", [*EXPLANATIONS, COVERAGE], ids=lambda page: page.stem)
def test_every_test_an_explanation_cites_exists(page):
    defined = {
        path: {
            _squash(name)
            for name in re.findall(r"^def (test_\w+)\(", path.read_text(), re.M)
        }
        for path in TESTS.rglob("*.py")
    }
    missing = []
    for name, files in _cited_tests(page):
        cited = {Path(file).name for file in files}
        if not any(
            _squash("test_" + name) in names
            for path, names in defined.items()
            if not cited or path.name in cited
        ):
            missing.append(f"{name} ({', '.join(files) or 'any test file'})")
    assert not missing, f"{page.name} cites tests that do not exist: {missing}"
