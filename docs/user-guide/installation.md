# Installation

## Supported platforms

Python 3.10 to 3.14. On Windows only sequence design runs; the design server
and reconstruction need Linux.

| Platform | Wheel architectures |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| Windows | x86-64 |

A source build needs a C compiler, a C++17 compiler, CMake and the Python
development headers ({doc}`../developer-guide/index`).

## Installing pulserver

```bash
pip install pulserver
```

This installs pypulseqpp, bartorch with PyTorch, blochsim, the ISMRMRD and
DICOM libraries, brainweb-dl and websockets.

The shipped EPI reconstruction also corrects susceptibility distortion when
PyHySCO is installed. PyHySCO is GPL-3.0-only and is never installed with
pulserver:

```bash
pip install 'bartorch[pyhysco]'
```

(site-packages)=
## Site packages

A site library holds packages outside the managed environment.
`PULSERVER_SITE_PACKAGES` names its directory; `pulserver site path` prints
it. It precedes the managed packages for plugins, reconstruction workers and
replay. Restart the services after changing it.

Install local wheels with the interpreter that will run them:

```bash
pulserver site --root /path/to/site/lib install ./my_qsm-1.2-py3-none-any.whl
```

This runs pip with `--target`, `--no-index`, `--no-deps` and `--upgrade`:
install dependencies as wheels explicitly. It records the wheel hashes, the
Python ABI and, for native wheels, the Torch build, and refuses a library
whose ABI, architecture or Torch build has changed. Bundled shared libraries
must load from the wheel's own paths (for example an ELF `$ORIGIN` RPATH).

A plugin declares its requirements as module-level literals:

```python
REQUIRES = ("my-qsm>=1.2",)
REQUIRES_IMPORTS = ("my_qsm._core", "my_qsm._cuda")
```

The plugin loaders check `REQUIRES` (versions, transitive requirements,
extras, markers) before running the plugin. Run this on each computer that
runs the plugin, before scanning:

```bash
pulserver site check --plugin /path/to/recon50.py
```

It resolves the requirements and imports each `REQUIRES_IMPORTS` module
(`--import MODULE` adds one). It does not run CUDA kernels: run the package's
GPU self-test too.

Declared dependencies are part of the design's identity. Reconstructed images
carry `PulserverReconstructionManifest` and `PulserverReconstructionDependencies`
(plugin source, package versions, wheel hashes) in their MRD attributes. The
same JSON is saved under `manifests/` beside the site library, or
`PULSERVER_PROVENANCE_DIR`.
