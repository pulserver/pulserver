# Installation

## Supported platforms

pulserver supports Python 3.10 through 3.14; CI tests both bounds on Linux. On
Windows, sequence design, the safety checks and conversion run from the wheel;
the warm design server and the reconstruction runtime do not, since they fork
one process per call, listen on Unix sockets and lock files with `fcntl`.

| Platform | Wheel architectures |
| --- | --- |
| Linux | x86-64, glibc (`manylinux`) |
| Windows | x86-64 |

Each wheel carries the compiled extension `pulserver._ext`. A source build needs
a C compiler, a C++17 compiler, CMake and the Python development headers. A
development installation is described in {doc}`../developer-guide/index`.

## Installing pulserver

```bash
pip install pulserver
```

This installs pypulseqpp, which designs the sequences; bartorch and PyTorch,
which the shipped reconstructions use; blochsim, with which the virtual scanner
simulates the signal and the shipped `fse3d` plugin optimizes its refocusing
trains; the ISMRMRD and DICOM libraries; and brainweb-dl and websockets, for the
virtual scanner's BrainWeb phantom and `pulserver console`. A reconstruction
plugin may import any other engine; the reconstruction proxy imports bartorch
into its spare workers ahead of a series.

The shipped EPI reconstruction also corrects susceptibility distortion when
PyHySCO is installed. PyHySCO is GPL-3.0-only and is therefore never installed
with pulserver:

```bash
pip install 'bartorch[pyhysco]'
```

(site-packages)=
## Site packages

A site library holds packages outside the environment an installer manages.
`PULSERVER_SITE_PACKAGES` names its directory, which a scanner installer may
configure through a Python startup hook; `pulserver site path` prints the active
path. The library precedes the managed packages and is available to sequence
plugins, reconstruction workers, offline replay and Python subprocesses using
that interpreter. Restart the design and reconstruction services after changing
packages, since modules already imported keep their code.

Install local wheels with the interpreter that will run them:

```bash
pulserver site --root /path/to/site/lib install ./my_qsm-1.2-py3-none-any.whl
```

This uses pip with `--target`, `--no-index`, `--no-deps` and `--upgrade`, so
private wheels need no package index; download or build dependencies as wheels
and install them explicitly. The command does not replace the managed
environment. A package can also be copied into the library, or installed with
`python -m pip install --target /path/to/site/lib --no-deps package.whl`.
`site install` records the wheel hashes and the installation's Python ABI; a
direct pip install or source copy does not create that record.

A plugin declares requirements as a module-level literal tuple or list:

```python
REQUIRES = ("my-qsm>=1.2",)
REQUIRES_IMPORTS = ("my_qsm._core", "my_qsm._cuda")
```

Both plugin loaders check `REQUIRES` before executing the plugin: installed
versions, transitive requirements, extras and environment markers. Direct URL
requirements belong to the installation command, not this declaration. A
source-only package needs distribution metadata for a version requirement.
`REQUIRES_IMPORTS` is an explicit preflight list, not a request to import GPU
libraries in the design server. Run this on each computer that runs the plugin,
before scanning:

```bash
pulserver site check --plugin /path/to/recon50.py
```

The check resolves requirements and imports each `REQUIRES_IMPORTS` module;
`--import MODULE` adds an import probe. It detects missing native libraries and
extension import failures but does not exercise CUDA kernels, so run the
package's GPU self-test on the reconstruction computer as well.

C++/CUDA wheels must match the running Python ABI, architecture, system-library
requirements and GPU runtime. pip checks wheel platform tags, which do not
establish PyTorch/CUDA binary compatibility. The site installer records the
Torch build for native wheels and refuses a recorded library after its Python
ABI, architecture or Torch build changes; use an empty library and compatible
wheels for an upgraded environment. Bundled shared libraries must be loadable by
the wheel's own paths (for example an ELF `$ORIGIN` RPATH).

Declared dependencies enter the sequence design identity and manifest.
Reconstruction results carry `PulserverReconstructionManifest` and the JSON
`PulserverReconstructionDependencies` in MRD image attributes. The same JSON is
saved under `manifests/` beside the site library, or `PULSERVER_PROVENANCE_DIR`
when set. It identifies the plugin source, resolved package versions, runtime,
measurement, installed site-package versions and recorded wheel hashes. Site
packages are recorded even when a plugin has no hard requirements, covering
optional backends; optional backends that a plugin can skip are not hard
requirements.

## Reporting problems

Report a reproducible defect, a documentation error or a narrowly scoped feature
request on the [GitHub issue tracker](https://github.com/pulserver/pulserver/issues),
with the pulserver, pypulseqpp and Python versions, the operating system, the
affected subpackage and the smallest reproducer: a plugin file, a short `.seq`
file, or the design call and its reply. A defect in sequence design belongs on
the [pypulseqpp tracker](https://github.com/pulserver/pypulseqpp/issues), and
one in a reconstruction algorithm on the
[bartorch tracker](https://github.com/mcencini/bartorch/issues). Usage questions
and design ideas go to
[GitHub Discussions](https://github.com/pulserver/pulserver/discussions).
Report a vulnerability through
[GitHub private vulnerability reporting](https://github.com/pulserver/pulserver/security/advisories/new),
as [`SECURITY.md`](https://github.com/pulserver/pulserver/blob/main/SECURITY.md)
states, not through a public issue.
