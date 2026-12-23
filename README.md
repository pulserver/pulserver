[![Tests](https://github.com/pulserver/pulserver/actions/workflows/test-ci.yml/badge.svg)](https://github.com/pulserver/pulserver/actions/workflows/test-ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pulserver.svg)](https://pypi.org/project/pulserver/)
[![Docs: stable](https://img.shields.io/badge/docs-stable-2b76ad)](https://pulserver.github.io/pulserver/stable/)
[![Virtual scanner](https://img.shields.io/badge/virtual%20scanner-project-ffbd28)](https://github.com/pulserver/pulserver-virtual-scanner)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffbd28.svg)](https://github.com/pulserver/pulserver/blob/main/LICENSE)

<!-- docs-start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/pulserver-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/pulserver-logo.svg" alt="pulserver" width="580">
</picture></p>

<p align="center"><b>pulserver is a Python framework for running <a href="https://pulseq.github.io/">Pulseq</a> sequences and their reconstructions on clinical MR scanners as vendor-native sequences.</b></p>

The independent [virtual scanner](https://github.com/pulserver/pulserver-virtual-scanner) runs the same plugins in simulation, without scanner hardware.

- **Documentation:** <https://pulserver.github.io/pulserver/stable/>
- **Source code:** <a href="https://github.com/pulserver/pulserver"><img src="https://cdn.simpleicons.org/github/808080" alt="" height="14"> pulserver/pulserver</a>
- **Bug reports:** <a href="https://github.com/pulserver/pulserver/issues"><img src="https://cdn.simpleicons.org/github/808080" alt="" height="14"> pulserver/pulserver#issues</a>
- **Try it out:** [Course, lesson 1](https://pulserver.github.io/pulserver/stable/generated/gallery/01-course/01_protocol_to_image.html)

## Main features

- **Sequence plugins.** A Python function returning a [pypulseqpp](https://pulserver.github.io/pypulseqpp/stable/) sequence; its arguments become UI parameters.
- **Reconstruction plugins.** A class that receives readouts sorted into k-space and returns images.
- **Live protocol feedback.** TE, TR, scan time and refusals on every edit.
- **Pre-playout checks.** Timing, gradient and slew limits, nerve stimulation, mechanical resonance, acoustic noise.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/architecture.svg" alt="pulserver architecture" width="900">
</picture></p>

## How it works

1. The scanner UI lists the plugin's parameters; each edit returns the achieved TE, TR and scan time, or a refusal.
2. On *Scan*, pulserver designs, checks and converts the sequence.
3. The scanner plays it and streams raw data; pulserver labels each readout.
4. The recon plugin returns DICOM images to the console.

## Installation

```bash
pip install pulserver
```

Python 3.10 to 3.14; services need Linux and Windows supports sequence design only. macOS support is temporarily suspended and unvalidated.

## Usage

```python
# sequences/gre.py
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
from pulserver.design import Evaluation, SequencePlugin, Float, UIParam


class Gre(SequencePlugin):
    protocol = {
        # ms on the scanner UI, s for gre2d
        UIParam.TE: Float(
            "te", default=8.0, unit="ms", scale=1e-3, range_min=2.0, range_max=20.0
        ),
        UIParam.FLIP: Float(
            "flip_angle_deg", default=12.0, unit="deg", range_min=1, range_max=90
        ),
    }

    def generate(self, system, protocol):
        return gre2d(system, **protocol.arguments)

    def evaluate(self, system, protocol):
        args = protocol.arguments  # SI units, as gre2d takes them
        # One TR: a single phase-encoding line, no calibration lines or dummies.
        args["ry"] = 128
        args["n_acs_y"] = 0
        args["n_dummy"] = 0
        seq = gre2d(system, **args)
        return Evaluation(protocol.replace({UIParam.TE: seq.definitions["TE"][0]}))
```

```bash
printf '[Limits]\nB0: 3.0\n[Limits End]\n' > system.txt
pulserver design list --plugins sequences --plugin gre --limits system.txt
```

## Documentation

- [User guide](https://pulserver.github.io/pulserver/stable/user-guide/index.html): installation, services, limits, sequence and reconstruction plugins.
- [Explanations](https://pulserver.github.io/pulserver/stable/explanations/index.html): the concepts behind the design calls, the checks and the reconstruction proxy.
- [Course](https://pulserver.github.io/pulserver/stable/examples/course.html): eight lessons from a protocol to an image.
- [API reference](https://pulserver.github.io/pulserver/stable/api/index.html): the plugin interface.
- [Technical reference](https://pulserver.github.io/pulserver/stable/technical-reference/index.html): internal formats, algorithms and interoperability specifications.
- [Developer guide](https://pulserver.github.io/pulserver/stable/developer-guide/index.html): development, testing and contribution to pulserver.

## Citation

To cite pulserver:

```bibtex
@inproceedings{cencini2025pulserver,
  title     = {Pulserver: an open-source Pulseq-based client-server framework for vendor agnostic, interactive {MR} sequence design},
  author    = {Cencini, Matteo and Wang, Kang and Huang, Sherry and Schulte, Rolf F. and Sprenger, Tim
               and Noll, Douglas C. and Tosetti, Michela and Nielsen, Jon-Fredrik},
  booktitle = {Proceedings of the International Society for Magnetic Resonance in Medicine},
  pages     = {1275},
  year      = {2025}
}
```

pulserver builds on Pulseq ([Layton et al., 2017](https://doi.org/10.1002/mrm.26235))
and the ISMRM raw data format ([Inati et al., 2017](https://doi.org/10.1002/mrm.26089));
cite those too.

## Contributing

Issues and pull requests: <https://github.com/pulserver/pulserver>.

## License

MIT, see [LICENSE](https://github.com/pulserver/pulserver/blob/main/LICENSE).
