"""Configuration for the pulserver documentation."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

from sphinx_gallery.sorting import ExplicitOrder

# The generator and the figure style live beside this file rather than on the
# path the build was started from.
sys.path.insert(0, str(Path(__file__).parent))

import colab  # noqa: E402
from figure_style import gallery_house_style  # noqa: E402

project = "pulserver"
copyright = "2024-2026, pulserver contributors"  # noqa: A001
author = "pulserver contributors"

extensions = [
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_gallery.gen_gallery",
    "myst_parser",
]

templates_path = ["_templates"]
# A gallery header is Markdown pulled into the generated index.rst by an
# include, so it travels into the output directory beside it and must not also
# be built as a page of its own.
exclude_patterns = ["build", "_build", "Thumbs.db", ".DS_Store", "**/_gallery_header.md"]

myst_enable_extensions = ["colon_fence", "deflist", "dollarmath", "linkify"]
myst_footnote_transition = False

# Named, not True: with True the pages to read are taken from the environment
# left by the previous build, which is empty on a clean checkout, and no stub is
# written at all. `api_objects.rst` carries every object list and is written
# ahead of autosummary's own handler.
autosummary_generate = ["api_objects.rst"]
autodoc_inherit_docstrings = True
autodoc_member_order = "bysource"
autodoc_typehints = "none"
autodoc_class_signature = "mixed"
autodoc_preserve_defaults = True

napoleon_numpy_docstring = True
napoleon_use_admonition_for_references = True
# Document class attributes directly on the class page. Napoleon creates
# Python-domain targets for the attribute descriptions and their types.
napoleon_use_ivar = False

pygments_style = "sphinx"
highlight_language = "python"

intersphinx_timeout = 10
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pypulseqpp": ("https://pulserver.github.io/pypulseqpp/latest/", None),
    "bartorch": ("https://pulserver.github.io/bartorch/latest/", None),
    "blochsim": ("https://pulserver.github.io/blochsim/latest/", None),
}


#: The gallery's subsections, in the order sphinx-gallery writes them. One
#: directory per landing page under ``docs/examples``; sphinx-gallery nests one
#: level only, so the hierarchy a reader navigates is built by those pages.
GALLERY_SECTIONS = [
    "../gallery/01-course",
    "../gallery/02-tours",
]

sphinx_gallery_conf = {
    "doc_module": "pulserver",
    "backreferences_dir": "generated/gallery_backreferences",
    "reference_url": {"pulserver": None},
    "examples_dirs": ["../gallery"],
    "gallery_dirs": ["generated/gallery"],
    # Every script is executed: the sections are ordered by the list above and
    # the scripts within a section by the numeric prefix of their file names.
    "filename_pattern": r".*\.py",
    "nested_sections": True,
    "subsection_order": ExplicitOrder(GALLERY_SECTIONS),
    "within_subsection_order": "FileNameSortKey",
    # sphinx-gallery calls rcdefaults() before each script, so the house style
    # is re-applied behind its own resets rather than set once in this file.
    "reset_modules": ("matplotlib", gallery_house_style),
    # Left off deliberately: it would strip the ignore flags before the page is
    # written, and _hide_ignored_code_from_the_page_only needs them there.
    "remove_config_comments": False,
    # The Markdown section headers travel into the output directory, where the
    # generated index.rst of each section pulls one in by an include. The root
    # index sphinx-gallery writes is an orphan, so the gallery contributes no
    # navigation entries of its own: `docs/examples/index.md` is the page the
    # global navigation points at, and the landing pages under it own the
    # example pages in hidden toctrees.
    "copyfile_regex": r".*\.md",
}

# `reset_modules` holds a function, which Sphinx cannot pickle into its
# configuration cache. The cache is an optimisation, and the build runs under
# `-W`, so the note it emits would otherwise fail it.
suppress_warnings = ["config.cache"]

# Parameter types written as prose or defaults in numpy docstrings
# ("default=None", "array_like", "optional") and types of other projects
# whose inventory is not mapped are not link targets.
nitpick_ignore_regex = [
    (r"py:class", r"default=.*"),
    (r"py:class", r"(optional|array_like|mapping|callable|ndarray|np\.ndarray|Path|torch\.Tensor|\d+(\.\d+)?)"),
    (r"py:class", r"(ismrmrd|torch|pydicom)\..*"),
    (r"py:class", r"(StrEnum|enum\.StrEnum)"),
    # Annotations of public dataclass fields and enum members that name a type
    # kept in a private module.
    (r"py:class", r"pulserver\.[a-z_.]*\._[a-z_]+\.\w+"),
]


class _InventoryOutageFilter(logging.Filter):
    """Drop the warning intersphinx logs when it cannot fetch an inventory.

    The message carries no warning type, so `suppress_warnings` has no name to
    match it by, and the build runs under `-W`: an outage at another project's
    documentation host would fail this build. Cross-references into a project
    whose inventory is missing render as their own text instead.
    """

    _MESSAGE = "failed to reach any of the inventories"

    def filter(self, record: logging.LogRecord) -> bool:
        return self._MESSAGE not in record.getMessage()


def _compact_signature(_app, what, _name, _obj, _options, _signature, return_annotation):
    """Render callable headings compactly; leave data and attributes unchanged."""
    if what in {"function", "method", "class"}:
        return "()", return_annotation
    return None


#: Where the README points its figures for readers on GitHub and PyPI, and
#: what those references become once the same file is the documentation's
#: landing page.
README_ASSETS = (
    "https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/",
    "_static/",
)


#: A README figure in two variants, chosen by the reader's colour scheme.
_PICTURE = re.compile(
    r"<picture>\s*<source[^>]*srcset=\"(?P<dark>[^\"]+)\"[^>]*>\s*"
    r"<img (?P<attributes>[^>]*)src=\"(?P<light>[^\"]+)\"(?P<rest>[^>]*)>\s*</picture>"
)


def _readme_for_docs(text: str) -> str:
    """The README with its figures read from this build.

    A ``<picture>`` becomes the two images the theme shows one of, since the
    theme's light and dark switch does not reach a media query.
    """
    text = text.replace(*README_ASSETS)
    return _PICTURE.sub(
        r'<img class="only-light" \g<attributes>src="\g<light>"\g<rest>>'
        r'<img class="only-dark" \g<attributes>src="\g<dark>"\g<rest>>',
        text,
    )


def _local_readme_assets(_app, docname, source):
    """Use built static assets when the repository README is the index page."""
    if docname == "index":
        source[0] = _readme_for_docs(source[0])


def _included_readme_assets(_app, _relative_path, parent_docname, content):
    """Rewrite the same references in the README pulled in by an ``include``.

    ``source-read`` fires on the landing page before its ``include`` runs, so
    the README's own text is never in the source that handler sees.
    """
    if parent_docname == "index":
        content[0] = _readme_for_docs(content[0])


def _public_bases(_app, _name, _obj, _options, bases):
    """List a private base as the nearest public class it is built on.

    A private class has no page to link to, and a public class built on one
    carries its documentation already.
    """
    bases[:] = [
        next(klass for klass in base.__mro__ if not klass.__name__.startswith("_"))
        if isinstance(base, type)
        else base
        for base in bases
    ]


def _own_members(module, cls, names):
    """The members of ``module.cls`` among ``names`` not inherited from ``collections.abc``.

    Their docstrings are written in the dict idiom (``D[k]``, ``d``), which is
    not a type expression to the NumPy parser, and they carry nothing specific
    to the class.
    """
    klass = getattr(importlib.import_module(module), cls)
    inherited = {"collections.abc", "_collections_abc"}
    return [
        name
        for name in names
        if getattr(getattr(klass, name, None), "__module__", None) not in inherited
    ]


def _remaining_attributes(module, cls, names):
    """Return attributes not documented in the class's NumPy-style docstring."""
    klass = getattr(importlib.import_module(module), cls)
    lines = (inspect.getdoc(klass) or "").splitlines()
    documented = set()
    for i, line in enumerate(lines[:-1]):
        if line != "Attributes" or not re.fullmatch(r"-{3,}", lines[i + 1]):
            continue
        for j in range(i + 2, len(lines)):
            line = lines[j]
            if not line or line[0].isspace():
                continue
            if j + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[j + 1]):
                break
            for name in line.partition(":")[0].split(","):
                name = name.strip()
                if name.isidentifier():
                    documented.add(name)
        break
    return [name for name in names if name not in documented]


@lru_cache(maxsize=1)
def _public_annotation_aliases():
    """Map implementation-qualified classes to their documented public names."""
    from api_objects import collect

    aliases = {}
    blocks = collect(Path(__file__).parent / "api")
    for module, _, names in blocks:
        owner = importlib.import_module(module)
        for name in names:
            obj = getattr(owner, name)
            if inspect.isclass(obj):
                implementation = f"{obj.__module__}.{obj.__qualname__}"
                public = f"{module}.{name}"
                if implementation != public:
                    aliases.setdefault(implementation, public)

    # These engine types are documented at their public top-level names.
    engine = importlib.import_module("pypulseqpp")
    for name in ("Opts", "Sequence"):
        obj = getattr(engine, name, None)
        if inspect.isclass(obj):
            aliases[f"{obj.__module__}.{obj.__qualname__}"] = f"pypulseqpp.{name}"
    return aliases


def _attribute_docstrings(_app, what, _name, _obj, _options, lines):
    """Normalize Napoleon's attribute directives without duplicating their content.

    NumPy-style grouped entries retain their shared description, but use one
    Python-domain signature per attribute so each can be referenced. Attribute
    types inferred from annotations use public rather than private module names.
    """
    if what not in {"class", "exception"}:
        return
    prefix = ".. attribute:: "
    aliases = None
    attribute_section = False
    result = []
    for line in lines:
        if line.startswith(prefix):
            if not attribute_section:
                result.extend([".. rubric:: Attributes", ""])
                attribute_section = True
                aliases = _public_annotation_aliases()
            names = [name.strip() for name in line[len(prefix) :].split(",")]
            if len(names) > 1 and all(name.isidentifier() for name in names):
                result.append(prefix + names[0])
                result.extend(" " * len(prefix) + name for name in names[1:])
                continue
        if attribute_section and line.startswith("   :type: "):
            line = re.sub(
                r"\b(?:[A-Za-z_]\w*\.)+[A-Za-z_]\w*\b",
                lambda match: aliases.get(match[0], match[0]),
                line,
            )
        result.append(line)
    lines[:] = result


#: Objects nearly every gallery example uses: their pages list no examples.
EVERYWHERE = {"pulserver.design.SequencePlugin", "pulserver.recon.ReconPlugin"}

#: Methods the design calls and the reconstruction proxy call on a plugin, which
#: a plugin does not override: its page lists them apart from the hooks.
SERVICE_MEMBERS = {
    "pulserver.design.SequencePlugin": ("listing", "validate", "design", "reads_exam"),
    "pulserver.recon.ReconPlugin": (
        "spawn",
        "startup",
        "receive",
        "receive_waveform",
        "flush",
    ),
}

autosummary_context = {
    "own_members": _own_members,
    "remaining_attributes": _remaining_attributes,
    "everywhere": EVERYWHERE,
    "service_members": SERVICE_MEMBERS,
}


def _hide_ignored_code_from_the_page_only() -> None:
    """Strip an example's hidden blocks from the page and from nothing else.

    sphinx-gallery removes the regions between ``sphinx_gallery_start_ignore``
    and ``sphinx_gallery_end_ignore`` once, before it writes either the page or
    the downloadable notebook, so the notebook is missing whatever the page
    hides and fails on the first cell that needed it. Removing them as the page
    is written instead leaves the downloadable script and notebook executable.

    A cell hidden in full renders as nothing rather than as an empty
    ``code-block`` directive. Its output is emitted separately and is kept
    either way.
    """
    from sphinx_gallery import gen_rst, py_source_parser

    strip = py_source_parser.remove_ignore_blocks

    def keep(code):
        strip(code)  # for its check that every flag has its partner
        return code

    py_source_parser.remove_ignore_blocks = keep

    original = gen_rst.codestr2rst

    def codestr2rst(code, *args, **kwargs):
        shown = strip(code)
        return original(shown, *args, **kwargs) if shown.strip() else ""

    gen_rst.codestr2rst = codestr2rst

    write_notebook = gen_rst.jupyter_notebook

    def jupyter_notebook(script_blocks, *args, **kwargs):
        """The notebook keeps the code, without the flags that hid it."""
        return write_notebook(
            [
                block._replace(content=_unflagged(block.content))
                for block in script_blocks
            ],
            *args,
            **kwargs,
        )

    gen_rst.jupyter_notebook = jupyter_notebook


def _unflagged(content: str) -> str:
    """``content`` without the comment lines that mark a hidden region."""
    return "\n".join(
        line
        for line in content.splitlines()
        if line.strip()
        not in ("# sphinx_gallery_start_ignore", "# sphinx_gallery_end_ignore")
    )


def _write_api_object_index(app) -> None:
    """Generate every object's stub page from a page outside the navigation tree.

    The API pages list their objects without ``:toctree:``; this collects the
    same lists into an orphan page that writes the stubs, so the sidebar shows
    the API pages without every class, method and attribute stub beneath them.
    """
    from api_objects import write

    write(app.srcdir)


def _write_plugin_pages(app) -> None:
    """Write the reference page of every shipped plugin from its declarations."""
    from plugin_pages import write

    write(app.srcdir)


def _object_toctree(_app, docname, source) -> None:
    """Place the stubs of an API page's objects under it in the sidebar."""
    if docname.startswith("api/"):
        from api_objects import page_toctree

        source[0] += page_toctree(source[0])


def _colab_badge(_app, docname, source) -> None:
    """Put the *Open in Colab* badge under an example page's title."""
    source[0] = colab.with_badge(source[0], docname, DOCS_RELEASE)


def _colab_notebooks(app, exception) -> None:
    """Write the Colab copies of the gallery notebooks into the built site."""
    if exception is None and app.builder.format == "html":
        colab.write(Path(app.srcdir), Path(app.outdir), DOCS_RELEASE)


def setup(app):
    """Install the filter ahead of Sphinx's own, which count the warning."""
    _hide_ignored_code_from_the_page_only()
    app.connect("autodoc-process-bases", _public_bases)
    app.connect("autodoc-process-signature", _compact_signature)
    # Napoleon expands NumPy-style Attributes before this callback.
    app.connect("autodoc-process-docstring", _attribute_docstrings, priority=600)
    app.connect("source-read", _local_readme_assets)
    app.connect("include-read", _included_readme_assets)
    app.connect("source-read", _colab_badge)
    app.connect("source-read", _object_toctree)
    app.connect("build-finished", _colab_notebooks)
    # Ahead of autosummary's own handler, which reads the sources for the
    # objects it writes stubs for: a page written after it would only be read
    # on the next build, and its stubs would be a build behind the templates.
    app.connect("builder-inited", _write_api_object_index, priority=100)
    app.connect("builder-inited", _write_plugin_pages, priority=100)
    handlers = logging.getLogger("sphinx").handlers
    if not handlers:
        print("conf.py: no Sphinx log handler; an inventory outage will fail the build")
    for handler in handlers:
        handler.filters.insert(0, _InventoryOutageFilter())


PAGES_URL = "https://pulserver.github.io/pulserver"

#: The canonical name of this build: ``latest`` for main, ``stable`` for a
#: release, which is what the page links point at.
DOCS_VERSION = os.environ.get("PULSERVER_DOCS_VERSION", "latest")

#: Which published version this build is: ``latest`` for main, the tag for a
#: release. The switcher marks it and warns on a page older than the newest
#: release.
DOCS_RELEASE = os.environ.get("PULSERVER_DOCS_RELEASE", "latest")

#: The theme decides whether to warn that a page is not the current release by
#: comparing this with the version marked preferred in `versions.json`, not by
#: the `version_match` below -- so leaving it unset warns on every page,
#: `stable` included. A release build carries its tag and matches; `latest` is
#: not a version and does not, which is what the banner is for.
version = release = DOCS_RELEASE

html_theme = "sphinx_book_theme"
html_theme_options = {
    "repository_url": "https://github.com/pulserver/pulserver",
    "repository_branch": "main",
    # Where the pages live in the repository: the edit button links to the
    # source file under it, and defaults to the repository root without this.
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_issues_button": True,
    "use_edit_page_button": True,
    "home_page_in_toc": True,
    # The list every published version is in, written beside the versions by
    # scripts/publish_docs.py. The page fetches it when it loads, so a build
    # served from anywhere else leaves the switcher out. The theme's check of
    # the list at build time is off: the list exists only once a version has
    # been published.
    "switcher": {
        "json_url": f"{PAGES_URL}/versions.json",
        "version_match": DOCS_RELEASE,
    },
    "check_switcher": False,
    "show_version_warning_banner": True,
    # The header carries no search field of its own: the sidebar's is the one.
    "navbar_persistent": [],
    # The sidebar carries the sections and their pages, not every object:
    # individual objects are reached from the tables on the API pages, whose
    # stubs are generated from `docs/api_objects.rst` and so never enter this
    # tree.
    "max_navbar_depth": 3,
    "show_navbar_depth": 1,
    "logo": {
        "image_light": "_static/pulserver-mark.svg",
        "image_dark": "_static/pulserver-mark-dark.svg",
        "alt_text": "pulserver",
    },
}

#: The theme's own sidebar, with the version switcher under the title.
html_sidebars = {
    "**": [
        "navbar-logo.html",
        "icon-links.html",
        "version-switcher.html",
        "search-button-field.html",
        "sbt-sidebar-nav.html",
    ]
}
html_baseurl = f"{PAGES_URL}/{DOCS_VERSION}/"
html_title = "pulserver documentation"
# Figures and theme assets are served from the documentation's static files.
html_static_path = ["_static"]
html_css_files = ["pulserver.css"]
html_js_files = ["capabilities.js"]
html_favicon = "_static/pulserver-mark.svg"
