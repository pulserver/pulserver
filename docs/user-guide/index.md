# User guide

This guide describes installation, configuration and operation of Pulserver.
For sequence and reconstruction plugin development, start with the
{doc}`../examples/course`.

```{toctree}
:hidden:

running
scanner-limits
virtual-scanner
```

## Choose a workflow

- **Develop plugins:** the {doc}`course <../examples/course>` starts with an acquisition on the virtual scanner and introduces the programming interfaces.
- **Run a virtual acquisition:** {doc}`virtual-scanner` describes command-line scans and the MaRGE console connected to the virtual scanner backend.
- **Configure scanner services:** {doc}`running` describes the design and reconstruction services; {doc}`scanner-limits` describes the scanner configuration used for sequence design, verification and conversion.

## Installation

```bash
pip install pulserver
```

Python 3.10 to 3.14 is supported. Installation includes pypulseqpp, bartorch
with PyTorch, blochsim, the ISMRMRD and DICOM libraries, brainweb-dl and
websockets.

Optional dependency for the shipped EPI reconstruction:

| Extra | Command | Adds |
| --- | --- | --- |
| `pyhysco` | `pip install 'bartorch[pyhysco]'` | Susceptibility-distortion correction in the shipped EPI reconstruction. PyHySCO is licensed under GPL-3.0-only and is not included in the standard Pulserver installation. |

## Platforms

Wheels are published for:

| Platform | Architectures |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| macOS | arm64 |
| Windows | x86-64 |

macOS and Windows support sequence design only. The design server and
reconstruction require Linux. macOS wheels may be added to a release after the
Linux and Windows wheels have been published; until then, `pip` builds the
sdist on macOS.
Building from source requires a C compiler, a C++17 compiler,
CMake and the Python development headers ({doc}`../developer-guide/index`).

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `PULSERVER_SITE_PACKAGES` | unset | Directory of the site library ({ref}`site-packages`). |
| `PULSERVER_PROVENANCE_DIR` | `manifests/` beside the site library | Output directory for reconstruction manifests. |
| `PULSERVER_DESIGN_SOCKET` | none | Unix socket of the warm design server ({ref}`warm-design-server`). |
| `PULSERVER_DESIGN_PUSH` | none | URL of the design intake to which generated designs are sent. |

## Getting help

| Topic | Where |
| --- | --- |
| Defects, documentation errors, feature requests | [Issue tracker](https://github.com/pulserver/pulserver/issues) |
| Usage questions, design ideas | [GitHub Discussions](https://github.com/pulserver/pulserver/discussions) |
| Vulnerabilities | [Private vulnerability reporting](https://github.com/pulserver/pulserver/security/advisories/new) |
