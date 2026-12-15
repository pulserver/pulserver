[![Tests](https://github.com/pulserver/pulserver/actions/workflows/test-ci.yml/badge.svg)](https://github.com/pulserver/pulserver/actions/workflows/test-ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pulserver.svg)](https://pypi.org/project/pulserver/)
[![Docs: stable](https://img.shields.io/badge/docs-stable-2b76ad)](https://pulserver.github.io/pulserver/stable/)
[![Virtual scanner: try it](https://img.shields.io/badge/virtual%20scanner-try%20it-ffbd28)](https://pulserver.github.io/MaRGE/)
[![License: MIT](https://img.shields.io/badge/license-MIT-ffbd28.svg)](https://github.com/pulserver/pulserver/blob/main/LICENSE)

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/pulserver-logo-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/pulserver-logo.svg" alt="pulserver" width="580">
</picture></p>

pulserver runs your own sequence on a clinical scanner like a product
sequence: the operator edits it in the scanner UI, and images return to the
console. Sequences are Pulseq, from pypulseqpp or any tool that writes a
`.seq` file.

You write two Python plugins: one designs the sequence, one reconstructs it.
pulserver answers the scanner UI, checks the sequence, converts it for the
scanner, and routes the raw data to your reconstruction.

<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/architecture-dark.svg">
  <img src="https://raw.githubusercontent.com/pulserver/pulserver/main/docs/_static/architecture.svg" alt="pulserver architecture" width="900">
</picture></p>

On the scanner, a vendor interpreter calls pulserver. pulserver never touches
the hardware.

## How it works

1. The operator opens your sequence; pulserver lists the parameters your
   sequence plugin declares (TE, TR, flip angle, matrix...).
2. On every edit, your plugin states whether the protocol is feasible and
   what it achieves (TE, TR, scan time). An impossible value shows your error
   message.
3. On *Scan*, pulserver designs the sequence, checks it (timing, gradient and
   slew limits, PNS, mechanical resonance, acoustic noise) and converts it
   for the scanner at the prescribed field of view.
4. The scanner plays it and streams the raw data.
5. pulserver labels the raw data from the sequence: encoding, counters,
   flags and trajectory. Your recon plugin receives readouts sorted into
   k-space and reconstructs each slice or volume when complete.
6. pulserver returns your images to the console as DICOM.

## The sequence plugin

A sequence plugin wraps a pypulseqpp sequence function and declares which
arguments the operator edits:

```python
# sequences/gre.py
from pypulseqpp.sequences.sequence.gre2D_sequence import gre2d
from pulserver.design import Evaluation, FloatParam, SequencePlugin, TimeParam, UIParam


class Gre(SequencePlugin):
    app = gre2d
    protocol = {
        # ms on the scanner UI, µs on the wire, s for gre2d
        UIParam.TE: TimeParam("te", range_min=2000, range_max=20000),
        UIParam.FLIP: FloatParam(
            "flip_angle_deg", unit="deg", range_min=1, range_max=90
        ),
    }

    def evaluate(self, system, protocol):
        arguments = protocol.arguments  # SI units, as gre2d takes them
        one_line = arguments | {"ry": 128, "n_acs_y": 0, "n_dummy": 0}  # one TR
        seq = self.app(system, **one_line)
        return Evaluation(protocol.replace({UIParam.TE: seq.definitions["TE"][0]}))
```

- `protocol` maps each scanner UI parameter (`UIParam`) to an argument, with
  unit and range. Other arguments keep their defaults.
- `evaluate` runs on every edit: here it designs one line and reads the TE.
  Raise to refuse a value; the operator reads the message.
- The whole scan is designed only on *Scan*.

pulserver ships plugins for gradient echo, multi-echo gradient echo, spin
echo, 3D FSE, MPRAGE, bSSFP and EPI, Cartesian and non-Cartesian, so
`--plugin gre2d` works as is. PROPELLER, ZTE and others are in
[pulserver-contrib](https://github.com/pulserver/pulserver-contrib).

## The recon plugin

A recon plugin receives an MRD stream, as in Gadgetron. Any framework can do
the maths; this one uses bartorch:

```python
# recon/pics.py
import torch
import bartorch.tools as bt

from bartorch import apps, priors
from pulserver import recon


class Pics(recon.ReconPlugin):
    def recon(self, context, branch, data):
        kspace = torch.from_numpy(data.data.kspace)[:, None]  # (coils, z, y, x)
        maps = bt.ecalib(kspace, maps=1)
        image = apps.pics(kspace, maps, regularizers=priors.Wavelet((-1, -2), 0.005))
        return recon.ReconResult(image.abs().squeeze(0).numpy())


PLUGIN = Pics()
```

- Readouts are placed in k-space by the counters your sequence's labels set
  (`pp.make_label`). `recon` runs when the closing flag arrives: the end of
  the scan by default, each slice with
  `triggers={"imaging": AcquisitionFlag.LAST_IN_SLICE}`.
- Return a `ReconResult`; pulserver writes the image geometry.
- The scanner names the recon independently of the sequence.

## Try it without a scanner

The virtual scanner plays your sequence on a phantom and streams the data to
your recon along the path of a real scan:

```bash
pip install pulserver bartorch
printf '[Limits]\nB0: 3.0\n[Limits End]\n' > system.txt
pulserver proxy --store designs --port 9002 --plugins recon &
pulserver scan --plugins sequences --plugin gre --reconstruction pics \
  --limits system.txt --store designs --recon 127.0.0.1:9002 --output images
```

Or try it in your browser: <https://pulserver.github.io/MaRGE/>.

## On a real scanner

The vendor interpreter calls `pulserver design` for steps 1 to 3 and streams
raw data to `pulserver proxy` for steps 4 to 6
([Running the services](https://pulserver.github.io/pulserver/stable/user-guide/running.html)).

pulserver's checks compute estimates; they do not establish scanner or patient
safety. The scanner's own routines check SAR and RF and gradient heating.

## Learn more

- [Course](https://pulserver.github.io/pulserver/stable/examples/course.html):
  eight lessons from a protocol to an image.
- [Documentation](https://pulserver.github.io/pulserver/stable/).

## How to cite

If you use pulserver in your work, please cite:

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
please cite those too.

## License

MIT, see [LICENSE](https://github.com/pulserver/pulserver/blob/main/LICENSE).
