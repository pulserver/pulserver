# Continuous integration and publishing

| Workflow | Runs on | Checks |
| --- | --- | --- |
| Style | every pull request, `main` | `scripts/format_and_lint.sh --check` |
| Tests | every pull request, `main` | the suite on Linux at Python 3.10 and 3.14; on Linux, also the coil models, bartorch reconstructions and console sequences |
| Docs | a maintainer's `/build-docs` comment on a pull request, `main`, release tags | the documentation build with every gallery script executed; publishes from `main` and tags only |
| Console | pull requests that change `docker/`, the console or the proxy | one exam scanned through the virtual scanner's console, the proxy and Gadgetron in Docker Compose |
| Image | pull requests that change `docker/`, `src/` or the build, `main` | the Docker image, scanned through its own console; published from `main` |
| Fields | on demand | the virtual coils' field maps and VOPs, solved with mariepy and published as an image |
| CodeQL | every pull request, `main` | static analysis |
| Release | release tags | wheels, PyPI and the GitHub release |

## Releases

Versions are derived from Git tags by `setuptools_scm`. Pushing a tag `vX.Y.Z`
runs the Release workflow, which builds the wheels (Linux x86-64 and
Windows x86-64, CPython 3.10 to 3.14) and the source distribution, publishes them to
PyPI through trusted publishing, and creates a GitHub release with Sigstore
signatures.

The Docs workflow publishes the documentation to the `gh-pages` branch, one
directory per version: `latest` from `main`, `vX.Y.Z` for each release tag, and
`stable`, a copy of the newest release. `scripts/publish_docs.py` places a
built site into that tree, retains the number of newest releases specified by `--keep`, in addition
to `latest` and `stable`, and updates the root redirect and the
`versions.json` file used by the version switcher.
