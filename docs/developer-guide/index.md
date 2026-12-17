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

The install compiles `pulserver._ext` from `src/cpp/` and `src/c/` and needs a C compiler, a C++17 compiler, CMake and the Python development headers. Windows wheels run sequence design only; the design server and the reconstruction runtime need Linux. The extension is not rebuilt on import: install again after changing `src/cpp/` or `src/c/`, or after switching to a branch that does.

## Repo structure

**src/pulserver/design**
: `SequencePlugin`, the protocol-bound sequence functions and their evaluation. Sequence construction itself belongs to pypulseqpp.

**src/pulserver/protocol**
: Protocol parameters and the text blocks that carry them to the interpreter.

**src/pulserver/host**
: The design calls, the `pulserver design` command, its warm server and the design store.

**src/pulserver/ir**
: Conversion of a sequence chain into the IR cache. Safety checks belong to `pypulseqpp.safety`.

**src/pulserver/proxy**
: Reconstruction proxy: design lookup, MRD enrichment, workers and queue.

**src/pulserver/recon**
: Reconstruction plugin contract and the runtime that drives it over MRD. Numerical routines belong to bartorch.

**src/pulserver/mrd**
: MRD acquisitions, header entries, images and readout tables.

**src/pulserver/validate**
: Checking a sequence against a recording of a machine playing it, or against its own cache.

**src/pulserver/virtual**
: The virtual scanner: console, scan clock, phantom, Fourier engine and raw-data client.

**src/pulserver/tools**
: General helpers for plugin authors.

**src/pulserver/_zoo**
: The shipped sequence and reconstruction plugins; they call the public API only.

**src/cpp**
: The extension `pulserver._ext`: the IR passes in `ir/` and the Fourier engine's timeline in `fourier/`. Runs on the host only.

**src/c**
: The C89 library a scanner links: cache reader and writer, accessors, protocol. It calls nothing in `src/cpp/`.

**tests**
: Tests run by pytest, in the layout of `src/`. `plugins/` and `recon_plugins/` hold the plugin files the services load.

**gallery**
: Course and Tours, one directory per section, executed when the documentation is built.

**docs**
: Sphinx sources: `user-guide/`, `examples/`, `explanations/`, `api/`, `technical-reference/`, `developer-guide/` and `misc/`.

**scripts**
: Formatting, documentation build and publishing, and `make_artwork.py`, which draws the logo and static figures.

## Linting

We use Ruff to format and lint, with the version pinned in `pyproject.toml`.

```bash
bash scripts/format_and_lint.sh
bash scripts/format_and_lint.sh --check
```

The first command rewrites files in place; the second only verifies. The pre-commit hook runs the same script on commit, and `pre-commit run --all-files` runs it on the whole tree before a pull request is requested for review. `src/c/` is ANSI C (C89), compiled with `-std=c90 -pedantic-errors`.

## Naming convention

We follow PEP 8. A file holding one class carries its name. Names say what an object does on its own. Scanner, protocol, Pulseq and MRD terms, units and frames follow {doc}`terminology`. Comments and docstrings describe the code as it is, never its history.

## Docstrings

Docstrings are NumPy style, with Parameters, Returns and an Examples snippet on every public object; `tests/test_docstrings.py` enforces it and runs the examples. A docstring states units, frames, composition order and return conventions, and nothing the signature already says.

## Testing

Tests are pytest functions and fixtures, never `unittest.TestCase`, and a test name states the invariant it protects.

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

The script builds the HTML into `docs/build/html`, executes every gallery script, and fails on a Sphinx warning. Check how your additions render before requesting a review. For a fast build without gallery execution:

```bash
python -m sphinx -n -W --keep-going -D plot_gallery=0 docs docs/build/html
```

## Adding new Examples

Examples are `.py` files with `# %%` cells in `gallery/`, one directory per section listed in `GALLERY_SECTIONS` in `docs/conf.py`. Every script runs at build time, so it needs data that is generated or hosted publicly; no data files go in commits. The landing page under `docs/examples/` lists each example.

## Pull requests

1. Fork `pulserver/pulserver` and clone the fork.
2. Add `https://github.com/pulserver/pulserver.git` as the `upstream` remote.
3. Create a focused branch from the current `main`.
4. Implement the change with a test, then run linting, the tests and the documentation build.
5. Commit and push the branch to your fork.
6. Open a pull request against `main`; the description states what changed, why, the validation commands with their results and the documentation impact.

Issues, discussions and pull requests follow the [code of conduct](https://github.com/pulserver/pulserver/blob/main/CODE_OF_CONDUCT.md). CI is described in {doc}`continuous-integration`.

## Release strategy

Versions come from Git tags (`vX.Y.Z`) through `setuptools_scm`. Releases are cut at regular intervals. A tag builds the wheels and the source distribution, publishes them to PyPI and creates the GitHub release.

## Compatibility

Python 3.10 to 3.14, with wheels for Linux x86-64 and Windows x86-64.

PyTorch 2.4 or newer.
