# User guide

```{toctree}
:hidden:

running
scanner-limits
virtual-scanner
```

## Installation

```bash
pip install pulserver
```

This installs pypulseqpp, bartorch with PyTorch, blochsim, the ISMRMRD and DICOM
libraries, brainweb-dl and websockets. Python 3.10 to 3.14.

| Extra | Command | Adds |
| --- | --- | --- |
| `pyhysco` | `pip install 'bartorch[pyhysco]'` | Susceptibility-distortion correction in the shipped EPI reconstruction. PyHySCO is GPL-3.0-only and is never installed with pulserver. |

## Platforms

Wheels are published for:

| Platform | Architectures |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| Windows | x86-64 |

On Windows only sequence design runs; the design server and reconstruction need
Linux. A source build needs a C compiler, a C++17 compiler, CMake and the Python
development headers ({doc}`../developer-guide/index`).

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `PULSERVER_SITE_PACKAGES` | unset | Directory of the site library ({ref}`site-packages`). |
| `PULSERVER_PROVENANCE_DIR` | `manifests/` beside the site library | Where reconstruction manifests are saved. |
| `PULSERVER_DESIGN_SOCKET` | none | Socket of the warm design server ({ref}`warm-design-server`). |
| `PULSERVER_DESIGN_PUSH` | none | URL each generated design is pushed to. |

## Getting help

| Topic | Where |
| --- | --- |
| Defects, documentation errors, feature requests | [Issue tracker](https://github.com/pulserver/pulserver/issues) |
| Usage questions, design ideas | [GitHub Discussions](https://github.com/pulserver/pulserver/discussions) |
| Vulnerabilities | [Private vulnerability reporting](https://github.com/pulserver/pulserver/security/advisories/new) |
