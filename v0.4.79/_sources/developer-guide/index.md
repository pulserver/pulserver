# Developer guide

This guide describes how to develop and contribute to Pulserver itself.
The {doc}`../examples/course` introduces the development of acquisition and
reconstruction plugins; the {doc}`../technical-reference/index` specifies the
internal interfaces and algorithms.

```{toctree}
:hidden:

documentation
terminology
continuous-integration
test-coverage
```

## Development install

```bash
git clone https://github.com/pulserver/pulserver.git
cd pulserver
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,doc]'
pre-commit install
```

Installation compiles `pulserver._ext` from `src/cpp/` and `src/c/`.
It requires a C compiler, a C++17 compiler, CMake and the Python development
headers. Windows wheels support sequence design only; the design server and
reconstruction runtime require Linux. Reinstall after modifying the native
sources in `src/cpp/` or `src/c/`, or switching to a branch with changes to
these sources. Python imports do not rebuild the extension.

## Repo structure

**src/pulserver/design**
: `SequencePlugin`, protocol bindings for sequence functions and protocol evaluation. Sequence construction is provided by pypulseqpp.

**src/pulserver/protocol**
: Protocol parameter definitions and serialization of the text blocks exchanged with the interpreter.

**src/pulserver/host**
: The design calls, the `pulserver design` command, its warm server and the design store.

**src/pulserver/ir**
: Conversion of a sequence chain into the IR cache. Safety checks belong to `pypulseqpp.safety`.

**src/pulserver/proxy**
: Reconstruction proxy: design lookup, MRD enrichment, workers and queue.

**src/pulserver/recon**
: Reconstruction plugin interface and the MRD reconstruction runtime. Numerical reconstruction routines are provided by bartorch.

**src/pulserver/mrd**
: MRD acquisitions, header entries, images and readout tables.

**src/pulserver/validate**
: Comparison of a Pulseq sequence with a recording of scanner playout or its IR cache.

**src/pulserver/virtual**
: The virtual scanner: console, scan clock, phantom, Fourier engine and raw-data client.

**src/pulserver/tools**
: General helpers for plugin authors.

**src/pulserver/_zoo**
: The shipped sequence and reconstruction plugins; they call the public API only.

**src/cpp**
: Sources of the host-side extension `pulserver._ext`: IR conversion in `ir/` and the Fourier engine's timeline in `fourier/`.

**src/c**
: C89 library linked by the scanner: cache reader and writer, accessors and protocol interface. It has no dependency on `src/cpp/`.

**tests**
: Pytest suite corresponding to the structure of `src/`. Test plugin files are in `plugins/` and `recon_plugins/`.

**gallery**
: Course and Tours, one directory per section, executed when the documentation is built.

**docs**
: Sphinx sources: `user-guide/`, `examples/`, `explanations/`, `api/`, `technical-reference/`, `developer-guide/` and `misc/`.

**scripts**
: Formatting, documentation build and publishing, and `make_artwork.py`, which draws the logo and static figures.

## Linting

Ruff formats and lints the Python sources using the version pinned in `pyproject.toml`.

```bash
bash scripts/format_and_lint.sh
bash scripts/format_and_lint.sh --check
```

The first command formats the files in place; `--check` verifies formatting
and linting without modifying them. The pre-commit hook runs the same script
on commit. Run `pre-commit run --all-files` before requesting review of a
pull request. The ANSI C (C89) sources in `src/c/` are compiled with
`-std=c90 -pedantic-errors`.

## Naming convention

Python naming follows PEP 8. A module defining a single class is named after the class. Names should identify an object's purpose without additional context. Scanner, protocol, Pulseq and MRD terms, units and frames follow {doc}`terminology`. Comments and docstrings describe the code as it is, never its history.

## Docstrings

Public API docstrings follow the NumPy style with Parameters, Returns and Examples sections as applicable. `tests/test_docstrings.py` checks the required sections and executes the examples. Document units, coordinate frames, composition order and return conventions when relevant without repeating information already specified by the signature.

## Testing

Write tests as pytest functions and fixtures, not `unittest.TestCase` subclasses. Test names should identify the invariants under test.

```bash
pytest -q
pytest -m slow
pytest -m cuda
```

| Marker | Selects |
| --- | --- |
| `slow` | Excluded from the default run |
| `cuda` | Needs a CUDA device; skips without one |

Numerical code that runs on CPU and CUDA is parametrised over both with the `device` fixture. The test that compiles `src/c/` as a 32-bit scanner build needs `gcc-multilib` and skips without it. All tests pass before a pull request is merged.

## Building the Documentation

```bash
bash scripts/build_docs.sh
```

The script executes every gallery example, builds HTML in `docs/build/html`
and treats Sphinx warnings as errors. Inspect the rendered changes before
requesting review. For a fast build without running the gallery:

```bash
python -m sphinx -n -W --keep-going -D plot_gallery=0 docs docs/build/html
```

## Adding new Examples

Write examples as `.py` files with `# %%` cells in `gallery/`.
Use the section directories listed in `GALLERY_SECTIONS` in `docs/conf.py`.
Every script executes during the documentation build, so generate data
within the example or use publicly hosted data. Do not commit data files.
List each example on its landing page under `docs/examples/`.

## Pull requests

1. Fork `pulserver/pulserver` and clone the fork.
2. Add `https://github.com/pulserver/pulserver.git` as the `upstream` remote.
3. Create a focused branch from the current `main`.
4. Implement the change with a test, then run linting, the tests and the documentation build.
5. Commit and push the branch to the fork.
6. Open a pull request against `main`; the description states the changes, their purpose, validation commands and results, and documentation impact.

Issues, discussions and pull requests follow the [code of conduct](https://github.com/pulserver/pulserver/blob/main/CODE_OF_CONDUCT.md). CI is described in {doc}`continuous-integration`.

## Release strategy

Versions are derived from Git tags (`vX.Y.Z`) using `setuptools_scm`. Releases occur at regular intervals. A release tag triggers a workflow that builds the wheels and source distribution, publishes them to PyPI and creates the GitHub release.

## Compatibility

Python 3.10 to 3.14, with wheels for Linux x86-64 and Windows x86-64.

PyTorch 2.4 or newer.
